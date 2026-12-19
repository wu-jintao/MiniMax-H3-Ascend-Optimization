#!/usr/bin/env bash
# Public two-die adapter. Requires a provisioned A3 environment. No dependency installs.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' 'Usage: bash tools/run_a3.sh IMPORT_ROOT MODEL_DIR [PORT]' \
      '       bash tools/run_a3.sh --plan IMPORT_ROOT' \
      'Requires a trusted checkout from prepare.py and two visible Ascend A3 dies.'
    exit 0
fi
plan=0
if [[ "${1:-}" == --plan ]]; then plan=1; shift; fi
if (( (plan && $# != 1) || (!plan && ($# < 2 || $# > 3)) )); then
    echo "Invalid arguments. See --help." >&2; exit 2
fi
candidate_omni=$(cd -- "$1" && pwd -P)
model_dir=${2:-}
port=${3:-18089}
[[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || { echo "Invalid port" >&2; exit 2; }
python3 "$here/prepare.py" --verify "$candidate_omni"
# shellcheck source=../wave15a/flags.sh
source "$here/../wave15a/flags.sh"
export PYTHONPATH="$candidate_omni${PYTHONPATH:+:$PYTHONPATH}"
npu="$candidate_omni/vllm_omni/diffusion/models/minimax_h3/npu"

if (( !plan )); then
    [[ "$(uname -s)-$(uname -m)" == Linux-aarch64 ]] || { echo 'Requires Linux/aarch64 on Ascend A3.' >&2; exit 1; }
    [[ -f "$model_dir/model_index.json" ]] || { echo 'Expected a local model directory.' >&2; exit 1; }
    root=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}
    [[ -n "$root" && -d "$root/include" ]] || { echo 'Source the CANN environment first.' >&2; exit 1; }
    compiler=$(command -v bisheng) || compiler=$root/compiler/ccec_compiler/bin/bisheng
    [[ -x "$compiler" ]] || { echo 'bisheng not found.' >&2; exit 1; }
    H3_PUBLIC_IMPORT_ROOT="$candidate_omni" python3 - <<'PY'
import importlib.util
import os
from pathlib import Path
import sys
import torch
import torch_npu

if torch.npu.device_count() != 2 or not all("910_93" in torch.npu.get_device_name(i) for i in range(2)):
    sys.exit("Expose exactly two Ascend A3 dies (910_93 family).")
for lib in ("vllm", "vllm_ascend", "vllm_omni", "mindiesd", "orjson", "triton"):
    if importlib.util.find_spec(lib) is None:
        sys.exit("Missing dependency " + lib)
expected = Path(os.environ["H3_PUBLIC_IMPORT_ROOT"]) / "vllm_omni/__init__.py"
if Path(importlib.util.find_spec("vllm_omni").origin).resolve() != expected.resolve():
    sys.exit("A different vllm_omni shadows the prepared tree.")
PY
    out=$(mktemp -d "${TMPDIR:-/tmp}/h3-ascend.XXXXXXXX")
    out=$(cd -- "$out" && pwd -P)
    export TMPDIR="$out"
    echo "Private build directory: $out"
    flags=(-x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off -std=c++17 -fPIC -shared
           -mllvm -cce-aicore-dcci-insert-for-scalar=false "-I$root/include")
    for inc in "$root/tikcpp/tikcfw" "$root/aarch64-linux/tikcpp/tikcfw"; do
        if [[ -d "$inc" ]]; then flags+=("-I$inc" "-I$inc/impl" "-I$inc/interface"); fi
    done
    [[ ! -d "$root/aarch64-linux/include" ]] || flags+=("-I$root/aarch64-linux/include")
    for lib in "$root/lib64" "$root/aarch64-linux/lib64" "$root/aarch64-linux/devlib"; do
        [[ ! -d "$lib" ]] || flags+=("-L$lib")
    done
fi

# Keep compilation serial so that errors are visible and a failure stops startup.
build_h3_kernel() {
    local name=$1 variable=$2
    shift 2
    [[ -f "$npu/$name.cpp" ]] || { echo "Missing $name" >&2; exit 1; }
    if (( plan )); then printf '%s -> %s  %s\n' "$name.cpp" "$variable" "$*"; return; fi
    "$compiler" "${flags[@]}" "$@" -lascendc_runtime -lruntime -lascendcl "$npu/$name.cpp" -o "$out/lib$name.so"
    export "$variable=$out/lib$name.so"
}
build_h3_kernel h3_fast_fa H3_NPU_FAST_FA_LIB -DH3_FA_WS_K=2048 \
    "-DH3_FA_WS_SLOTS=$H3_NPU_FA_WS_SLOTS" "-DH3_FA_L2_BYPASS_OUT=$H3_NPU_FA_L2_BYPASS_OUT" \
    -DH3_FA_VCG_REDUCE=0 "-DH3_FA_STRIDED_VSUB=$H3_NPU_FA_STRIDED_VSUB" \
    -DH3_FA_BALANCED_TAIL=1 -DH3_FA_HEAD_LOCAL_TAIL=1 -ldl
build_h3_kernel h3_fast_qkv_bnsd H3_NPU_FAST_QKV_BNSD_LIB -DH3_QKV_MODE=1
build_h3_kernel h3_fast_mod H3_NPU_FAST_MOD_LIB "-DH3_MOD_FUSE_W_SC1=$H3_NPU_MOD_FUSE_W_SC1" \
    "-DH3_MOD_L2_BYPASS_RES=$H3_NPU_MOD_L2_BYPASS_RES" "-DH3_MOD_ELIDE_BARRIER=$H3_NPU_MOD_ELIDE_BARRIER"
build_h3_kernel h3_vae_fast_ops H3_NPU_VAE_FAST_CCE_LIB
build_h3_kernel h3_vae_postproc H3_NPU_VAE_POSTPROC_LIB
fc1_defs=(-ldl)
if [[ "$H3_NPU_FC1_L2_BYPASS_OUT" == 1 ]]; then fc1_defs+=(-DH3_FC1_L2_BYPASS_OUT); fi
build_h3_kernel h3_fused_fc1_swiglu H3_NPU_FUSED_FC1_SWIGLU_LIB "${fc1_defs[@]}"
build_h3_kernel h3_fused_qkv_rope_bnsd H3_NPU_FUSED_QKV_BNSD_LIB -DH3_QKV_SWIZZLE_M=16 -ldl
build_h3_kernel h3_fast_gemm_nz H3_NPU_FAST_GEMM_NZ_LIB
if (( plan )); then
    echo "TP2 • encoder_fast=$H3_NPU_ENCODER_FAST • QKV split=$H3_NPU_QKV_NSLICE_SPLIT • FC1 split=$H3_NPU_FC1_NSLICE_SPLIT"
    exit 0
fi
exec python3 -m vllm.entrypoints.cli.main serve "$model_dir" --omni \
    --host 127.0.0.1 --port "$port" --served-model-name MiniMaxAI/MiniMax-H3-Image \
    --stage-init-timeout 3600 --init-timeout 3600 --num-weight-load-threads 1 \
    --disable-multithread-weight-load --enforce-eager --num-gpus 2 --tensor-parallel-size 2 \
    --usp 1 --text-encoder-tp-size 2 \
    --cache-config '{"minimax_h3_adaln_cache":true,"minimax_h3_adaln_offload":true}' \
    --diffusion-attention-backend FLASH_ATTN
