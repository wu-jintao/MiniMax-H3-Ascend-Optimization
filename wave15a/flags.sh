# Wave15A defaults for the public two-die launcher.
# The original outer script selected the reference text encoder before loading.
# CANN / Ascend A3 runtime defaults (all overridable for A/B ablation).
export TE_PARALLEL_COMPILER=${TE_PARALLEL_COMPILER:-1}
export MAX_COMPILE_CORE_NUMBER=${MAX_COMPILE_CORE_NUMBER:-1}
export CANN_KNOWLEDGE_BANK_PROCESS_NUM=${CANN_KNOWLEDGE_BANK_PROCESS_NUM:-1}
export VLLM_TARGET_DEVICE=${VLLM_TARGET_DEVICE:-npu}
export VLLM_OMNI_TARGET_DEVICE=${VLLM_OMNI_TARGET_DEVICE:-npu}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
export VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-0}
export VLLM_USE_RUST_BENCH=${VLLM_USE_RUST_BENCH:-0}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTHONDONTWRITEBYTECODE=${PYTHONDONTWRITEBYTECODE:-1}

# Baseline B8 compatibility knobs (retained for clean A/B fallback).
export H3_ADALN_RESIDENT_PREFIX_LAYERS=${H3_ADALN_RESIDENT_PREFIX_LAYERS:-16}
export H3_NPU_ADALN_CPU_VOTE=${H3_NPU_ADALN_CPU_VOTE:-1}
export H3_NPU_SERIAL_TENSOR_PREFETCH=${H3_NPU_SERIAL_TENSOR_PREFETCH:-1}
export H3_NPU_SERIAL_TENSOR_PREFETCH_READERS="${H3_NPU_SERIAL_TENSOR_PREFETCH_READERS:-2}"

# Wave 0 + Wave 1 + Wave 2 + Wave 3 + Wave 4B + Wave 5 compliant optimization flags (every flag overridable via environment).
# 1. Cold-start bounded async weight prefetch & vision-tower skip (text-to-image only).
#    Keep H3_NPU_RANK0_BCAST_LOAD=0 default (dual-rank staggered prefetch beats single-rank NAS throttle).
export H3_NPU_FAST_WEIGHT_LOAD=${H3_NPU_FAST_WEIGHT_LOAD:-1}
export H3_NPU_RANK0_BCAST_LOAD=${H3_NPU_RANK0_BCAST_LOAD:-0}
export H3_NPU_PREFETCH_RING_MB=${H3_NPU_PREFETCH_RING_MB:-512}
export H3_NPU_PREFETCH_WORKERS=${H3_NPU_PREFETCH_WORKERS:-6}
export H3_NPU_LARGE_TENSOR_TRIM_MB=${H3_NPU_LARGE_TENSOR_TRIM_MB:-768}
export H3_NPU_STAGGER_SHARDS=${H3_NPU_STAGGER_SHARDS:-1}
export H3_NPU_SKIP_VISION_TOWER=${H3_NPU_SKIP_VISION_TOWER:-1}

# 2. Static weight-only PDD AdaLN precomputation, lossless FRACTAL_NZ layout & MC2 Megatron-SP
#    (Wave 8A native AGMM comm_mode=aiv + gather_output=True + FRACTAL_NZ on QKV+FC1 + MMRS aiv+NZ on out_proj+fc2;
#     ATB LCOC retained as opt-in fallback via H3_NPU_MC2_ATB_LCOC=1).
export H3_NPU_ADALN_PRECOMPUTE_FREE=${H3_NPU_ADALN_PRECOMPUTE_FREE:-1}
export H3_NPU_WEIGHT_NZ=${H3_NPU_WEIGHT_NZ:-1}
export H3_NPU_MC2_SP=${H3_NPU_MC2_SP:-1}
export H3_NPU_MC2_OUT_NZ_RS=${H3_NPU_MC2_OUT_NZ_RS:-0}
export H3_NPU_MC2_MMRS_COMM_MODE=${H3_NPU_MC2_MMRS_COMM_MODE:-aiv}
export H3_NPU_MC2_MMRS_COMM_TURN=${H3_NPU_MC2_MMRS_COMM_TURN:-8}
export H3_NPU_MC2_MMRS_NZ=${H3_NPU_MC2_MMRS_NZ:-1}
export H3_NPU_MC2_AGMM_COMM_MODE=${H3_NPU_MC2_AGMM_COMM_MODE:-aiv}
export H3_NPU_MC2_AGMM_NZ=${H3_NPU_MC2_AGMM_NZ:-1}
export H3_NPU_MC2_AGMM_FC1=${H3_NPU_MC2_AGMM_FC1:-1}
export H3_NPU_MC2_AGMM_QKV_COMM_TURN=${H3_NPU_MC2_AGMM_QKV_COMM_TURN:-0}
export H3_NPU_MC2_AGMM_FC1_COMM_TURN=${H3_NPU_MC2_AGMM_FC1_COMM_TURN:-0}
export H3_NPU_MC2_ATB_LCOC=${H3_NPU_MC2_ATB_LCOC:-0}
export H3_NPU_FC1_LINEAR_ND=${H3_NPU_FC1_LINEAR_ND:-1}
export ATB_SHARE_MEMORY_NAME_SUFFIX=${ATB_SHARE_MEMORY_NAME_SUFFIX:-h3_${port}_$$}
export LCAL_COMM_ID=${LCAL_COMM_ID:-127.0.0.1:$((27000 + (port % 1000)))}
export LCCL_DETERMINISTIC=${LCCL_DETERMINISTIC:-0}
export H3_NPU_TRIM_SP_ROWS=${H3_NPU_TRIM_SP_ROWS:-1}
export H3_NPU_SP_FINAL_LAYER=${H3_NPU_SP_FINAL_LAYER:-1}
export H3_NPU_FUSE_BLOCK_BOUNDARY=${H3_NPU_FUSE_BLOCK_BOUNDARY:-1}
export H3_NPU_BATCH_DIT=${H3_NPU_BATCH_DIT:-0}
export H3_NPU_BATCH_MAX_SEQS=${H3_NPU_BATCH_MAX_SEQS:-5}
export H3_NPU_BATCH_MAX_WAIT_MS=${H3_NPU_BATCH_MAX_WAIT_MS:-500}
export H3_NPU_BATCH_STABLE_WINDOW_MS=${H3_NPU_BATCH_STABLE_WINDOW_MS:-250}
export H3_NPU_BATCH_PACK_SIZES=${H3_NPU_BATCH_PACK_SIZES:-3,5}

# 3. Wave 10/11/12/13/14/15 offline-compiled DAV_2201 native C++ kernels:
#    - h3_fast_fa.cpp (Wave 15 V10.1 WS_K=2048 2-slot 42.5 MiB L2 ring, balanced last-2 KV split + head-local tail + zero-drain partial fold + strided vsub + 1/l vmul + early P_READY)
#    - h3_fast_qkv_bnsd.cpp (pure 40-AIV Mode 1 S_BLK=32/H_CHUNK=2 bit-exact QKV->QK-Norm+RoPE+q_scale+BNSD+FP16 V)
#    - h3_fast_mod.cpp (Wave 14 V2 pure 40-AIV UB IndexCache zero-scalar-GM + barrier elision + W*(1+scale) hoist + in-place residual)
#    - h3_vae_fast_ops.cpp (pure 40-AIV NPUGraph-safe VAE QKV-Norm-RoPE-BNSD + Res-Scale-RMSNorm w/ w2.bias absorption + SwiGLU)
#    - h3_vae_postproc.cpp (Wave 15 pure 40-AIV bit-exact fused VAE reorder+blend+unnorm+uint8 HWC)
#    - h3_fused_fc1_swiglu.cpp (v2 MIX_AIC_1_2 fused FRACTAL_NZ FC1+SwiGLU + N-slice zero-double-read + L2_BYPASS_OUT + VAE bias/arbitrary-M)
#    - h3_fused_qkv_rope_bnsd.cpp (v2 MIX_AIC_1_2 fused FRACTAL_NZ QKV+QK-Norm+RoPE+q_scale+BNSD + N-slice + B=1..8 batched)
#    - h3_fast_gemm_nz.cpp (v2 pure 20-AIC 0-AIV FRACTAL_NZ GEMM arbitrary-M for VAE w2 + opt-in RowProj)
export H3_NPU_FAST_FA=${H3_NPU_FAST_FA:-1}
export H3_NPU_FA_V6_UNIT_SCALE=${H3_NPU_FA_V6_UNIT_SCALE:-1}
export H3_NPU_FA_WS_SLOTS=${H3_NPU_FA_WS_SLOTS:-2}
export H3_NPU_FA_L2_BYPASS_OUT=${H3_NPU_FA_L2_BYPASS_OUT:-1}
export H3_NPU_FA_STRIDED_VSUB=${H3_NPU_FA_STRIDED_VSUB:-1}
export H3_NPU_FAST_QKV_BNSD=${H3_NPU_FAST_QKV_BNSD:-1}
export H3_NPU_FAST_MOD_CCE=${H3_NPU_FAST_MOD_CCE:-1}
export H3_NPU_MOD_FUSE_W_SC1=${H3_NPU_MOD_FUSE_W_SC1:-1}
export H3_NPU_MOD_L2_BYPASS_RES=${H3_NPU_MOD_L2_BYPASS_RES:-0}
export H3_NPU_MOD_ELIDE_BARRIER=${H3_NPU_MOD_ELIDE_BARRIER:-2}
export H3_NPU_VAE_FAST_CCE=${H3_NPU_VAE_FAST_CCE:-1}
export H3_NPU_VAE_POSTPROC_CCE=${H3_NPU_VAE_POSTPROC_CCE:-1}
export H3_NPU_VAE_FAST_GEMM=${H3_NPU_VAE_FAST_GEMM:-1}
export H3_NPU_FUSED_FC1_SWIGLU=${H3_NPU_FUSED_FC1_SWIGLU:-1}
export H3_NPU_FC1_L2_BYPASS_OUT=${H3_NPU_FC1_L2_BYPASS_OUT:-1}
export H3_NPU_FUSED_QKV_BNSD=${H3_NPU_FUSED_QKV_BNSD:-1}
export H3_NPU_FUSED_ROWPROJ_MOD=${H3_NPU_FUSED_ROWPROJ_MOD:-0}
export H3_NPU_FUSED_COMM_MODE=${H3_NPU_FUSED_COMM_MODE:-nslice}
export H3_NPU_FC1_NSLICE_SPLIT=${H3_NPU_FC1_NSLICE_SPLIT:-6}
export H3_NPU_QKV_NSLICE_SPLIT=${H3_NPU_QKV_NSLICE_SPLIT:-6}
export H3_NPU_BATCH_TEXT_ENCODER=${H3_NPU_BATCH_TEXT_ENCODER:-0}
export MINDIE_SD_FA_TYPE=${MINDIE_SD_FA_TYPE:-ascend_laser_attention}
export H3_NPU_LASER_ABSORB_SCALE=${H3_NPU_LASER_ABSORB_SCALE:-1}
export H3_NPU_LASER_FAST_PREPROCESS=${H3_NPU_LASER_FAST_PREPROCESS:-1}
export H3_NPU_LASER_REUSE_OUT_BSND=${H3_NPU_LASER_REUSE_OUT_BSND:-1}
export H3_NPU_FUSED_QKV_LASER=${H3_NPU_FUSED_QKV_LASER:-1}
export H3_NPU_QKV_SPLIT_I32=${H3_NPU_QKV_SPLIT_I32:-1}
export H3_NPU_FAST_MODULATION=${H3_NPU_FAST_MODULATION:-1}
export H3_NPU_MOD_HOIST_ROWS2=${H3_NPU_MOD_HOIST_ROWS2:-0}
export H3_NPU_MOD_NUM_PROGS=${H3_NPU_MOD_NUM_PROGS:-40}
export H3_NPU_SINGLE_REFINER=${H3_NPU_SINGLE_REFINER:-1}

# 4. Native VAE fast init + B221 1-shot NPUGraph (w/ rank-1 pad) + FRACTAL_NZ + native BF16 npu_rms_norm + fused ops + rank-0 vectorized assembly.
export H3_NPU_VAE_FAST_INIT=${H3_NPU_VAE_FAST_INIT:-1}
export H3_NPU_VAE_NATIVE_BATCH=${H3_NPU_VAE_NATIVE_BATCH:-221}
export H3_NPU_VAE_BATCH_GRAPH=${H3_NPU_VAE_BATCH_GRAPH:-1}
export H3_NPU_VAE_GRAPH_NZ=${H3_NPU_VAE_GRAPH_NZ:-1}
export H3_NPU_VAE_FUSED_OPS=${H3_NPU_VAE_FUSED_OPS:-1}
export H3_NPU_VAE_BF16_RMSNORM=${H3_NPU_VAE_BF16_RMSNORM:-1}
export H3_NPU_VAE_RANK0_ONLY=${H3_NPU_VAE_RANK0_ONLY:-1}
export H3_NPU_VAE_TILE_GRAPH=${H3_NPU_VAE_TILE_GRAPH:-0}

# 5. TextEncoder (Qwen3-VL-32B 50 retained layers): zero-drift Split-NZ + O(1) load_to_device + skip redundant broadcast/CPU bounce when FAST=0.
export H3_NPU_ENCODER_FAST=${H3_NPU_ENCODER_FAST:-0}
export H3_NPU_ENCODER_SAFE_OPTS=${H3_NPU_ENCODER_SAFE_OPTS:-1}
export H3_NPU_ENCODER_FAST_ROPE=${H3_NPU_ENCODER_FAST_ROPE:-1}
export H3_NPU_ENCODER_GQA=${H3_NPU_ENCODER_GQA:-1}

# 6. Pinned async D2H + lossless level-0 parallel PNG/Base64 direct JSON assembly.
export H3_NPU_ASYNC_D2H=${H3_NPU_ASYNC_D2H:-1}
export H3_NPU_FAST_PNG_JSON=${H3_NPU_FAST_PNG_JSON:-1}

# 7. Ascend HCCL/CANN scheduler for two dies.
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-512}
# Explicitly unset HCCL_OP_EXPANSION_MODE by default (even if the base container exported AIV)
# so dual-stream AllGather runs on dedicated SDMA engines with zero AIV contention against
# MIX_AIC_1_2 A1/A2 kernels; MC2 MMRS comm_mode="aiv" still runs at full speed.
# Opt-in override via H3_NPU_HCCL_OP_EXPANSION_MODE.
if [[ -n "${H3_NPU_HCCL_OP_EXPANSION_MODE:-}" ]]; then
    export HCCL_OP_EXPANSION_MODE="$H3_NPU_HCCL_OP_EXPANSION_MODE"
else
    unset HCCL_OP_EXPANSION_MODE 2>/dev/null || true
fi
export HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-false}
export NPU_ASD_ENABLE=${NPU_ASD_ENABLE:-0}
export COMBINED_ENABLE=${COMBINED_ENABLE:-1}
export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_PROC_BIND=${OMP_PROC_BIND:-false}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export ACLNN_CACHE_LIMIT=${ACLNN_CACHE_LIMIT:-50000}
# Keep TASK_QUEUE_ENABLE=1 default for NPUGraph safety; override with =2 to A/B test.
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
