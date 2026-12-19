# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stream Ascend ATB LCOC (`libatb.so` + `liblcal.so`) wrapper for TP=2.

Provides lossless, bit-exact BF16 `ALL_GATHER_LINEAR` with native `FRACTAL_NZ`
(`ACL_FORMAT_FRACTAL_NZ`) or `ND` weight support on Ascend 910C/A3 intra-package
SIO links via a tiny offline-compiled C++ `ctypes` shim. Falls back cleanly to
standard `torch_npu` MC2/HCCL ops whenever ATB/LCAL headers, libraries, or
compiler are unavailable.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import ctypes
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_ATB_DEFAULT_HOME = "/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1"
_CANN_INCLUDE_CANDIDATES = (
    "/usr/local/Ascend/cann-9.2.1/include",
    "/usr/local/Ascend/ascend-toolkit/latest/include",
)
_CANN_LIB_CANDIDATES = (
    "/usr/local/Ascend/cann-9.2.1/lib64",
    "/usr/local/Ascend/ascend-toolkit/latest/lib64",
)

_ATB_LCOC_CPP_SRC = r"""#include <cstdint>
#include <string>
#include <acl/acl.h>
#include "atb/atb_infer.h"

static atb::Tensor make_tensor_2d(void *ptr, int64_t d0, int64_t d1, int nz_mode) {
    atb::Tensor t;
    t.desc.dtype = ACL_BF16;
    t.desc.format = (nz_mode == 2) ? ACL_FORMAT_FRACTAL_NZ : ACL_FORMAT_ND;
    t.desc.shape.dimNum = 2;
    t.desc.shape.dims[0] = d0;
    t.desc.shape.dims[1] = d1;
    t.deviceData = ptr;
    t.dataSize = static_cast<uint64_t>(d0) * static_cast<uint64_t>(d1) * 2ULL;
    return t;
}

extern "C" {

void* atb_lcoc_create_ctx(void *stream, int *out_st) {
    atb::Context *ctx = nullptr;
    atb::Status st = atb::CreateContext(&ctx);
    if (st != 0 || ctx == nullptr) {
        if (out_st) *out_st = st ? st : -1;
        return nullptr;
    }
    if (stream != nullptr) {
        ctx->SetExecuteStream(reinterpret_cast<aclrtStream>(stream));
    }
    if (out_st) *out_st = 0;
    return ctx;
}

int atb_lcoc_set_stream(void *vctx, void *stream) {
    if (vctx == nullptr || stream == nullptr) return -1;
    auto *ctx = reinterpret_cast<atb::Context *>(vctx);
    return ctx->SetExecuteStream(reinterpret_cast<aclrtStream>(stream));
}

void atb_lcoc_destroy_ctx(void *vctx) {
    if (vctx == nullptr) return;
    atb::DestroyContext(reinterpret_cast<atb::Context *>(vctx));
}

void* atb_lcoc_create_ag_linear(
    int rank,
    int world,
    int trans_w,
    const char *domain,
    int *out_st
) {
    atb::infer::LinearParallelParam p;
    p.type = atb::infer::LinearParallelParam::ALL_GATHER_LINEAR;
    p.backend = "lcoc";
    p.rank = rank;
    p.rankSize = world;
    p.rankRoot = 0;
    p.transWeight = (trans_w != 0);
    p.hasResidual = false;
    p.keepIntermediate = false;
    p.commMode = atb::infer::COMM_MULTI_PROCESS;
    p.commDomain = (domain != nullptr) ? domain : "0";
    p.quantType = atb::infer::LinearParallelParam::QUANT_TYPE_UNQUANT;
    p.outDataType = ACL_DT_UNDEFINED;
    atb::Operation *op = nullptr;
    atb::Status st = atb::CreateOperation(p, &op);
    if (out_st) *out_st = st;
    if (st != 0 || op == nullptr) return nullptr;
    return op;
}

void atb_lcoc_destroy_op(void *vop) {
    if (vop == nullptr) return;
    atb::DestroyOperation(reinterpret_cast<atb::Operation *>(vop));
}

int atb_lcoc_setup_2in1out(
    void *vctx,
    void *vop,
    void *x,
    int64_t xm,
    int64_t xk,
    void *w,
    int64_t w0,
    int64_t w1,
    int w_nz,
    void *y,
    int64_t ym,
    int64_t yn,
    uint64_t *ws_out
) {
    if (vctx == nullptr || vop == nullptr) return -1;
    auto *ctx = reinterpret_cast<atb::Context *>(vctx);
    auto *op = reinterpret_cast<atb::Operation *>(vop);
    atb::VariantPack vp;
    vp.inTensors = {make_tensor_2d(x, xm, xk, 0), make_tensor_2d(w, w0, w1, w_nz)};
    vp.outTensors = {make_tensor_2d(y, ym, yn, 0)};
    uint64_t ws = 0;
    atb::Status st = op->Setup(vp, ws, ctx);
    if (ws_out) *ws_out = ws;
    return st;
}

int atb_lcoc_exec_2in1out(
    void *vctx,
    void *vop,
    void *x,
    int64_t xm,
    int64_t xk,
    void *w,
    int64_t w0,
    int64_t w1,
    int w_nz,
    void *y,
    int64_t ym,
    int64_t yn,
    void *ws,
    uint64_t ws_sz
) {
    if (vctx == nullptr || vop == nullptr) return -1;
    auto *ctx = reinterpret_cast<atb::Context *>(vctx);
    auto *op = reinterpret_cast<atb::Operation *>(vop);
    atb::VariantPack vp;
    vp.inTensors = {make_tensor_2d(x, xm, xk, 0), make_tensor_2d(w, w0, w1, w_nz)};
    vp.outTensors = {make_tensor_2d(y, ym, yn, 0)};
    return op->Execute(vp, reinterpret_cast<uint8_t *>(ws), ws_sz, ctx);
}

}  // extern "C"
"""

_SRC_HASH = hashlib.sha256(_ATB_LCOC_CPP_SRC.encode("utf-8")).hexdigest()[:12]
_LOADED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED: bool = False


def _resolve_atb_paths() -> tuple[Path, Path, Path, Path] | None:
    """Return ``(atb_inc, atb_lib, cann_inc, cann_lib)`` if ATB + CANN exist."""
    atb_home = Path(os.environ.get("ATB_HOME_PATH", _ATB_DEFAULT_HOME))
    atb_inc = atb_home / "include"
    atb_lib = atb_home / "lib"
    if not (atb_inc / "atb" / "atb_infer.h").is_file():
        return None
    if not (atb_lib / "libatb.so").is_file() or not (atb_lib / "liblcal.so").is_file():
        return None

    cann_inc: Path | None = None
    for cand in _CANN_INCLUDE_CANDIDATES:
        p = Path(cand)
        if (p / "acl" / "acl.h").is_file():
            cann_inc = p
            break
    if cann_inc is None:
        ascend_home = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH")
        if ascend_home:
            p = Path(ascend_home) / "include"
            if (p / "acl" / "acl.h").is_file():
                cann_inc = p

    cann_lib: Path | None = None
    for cand in _CANN_LIB_CANDIDATES:
        p = Path(cand)
        if (p / "libascendcl.so").is_file():
            cann_lib = p
            break
    if cann_lib is None:
        ascend_home = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH")
        if ascend_home:
            p = Path(ascend_home) / "lib64"
            if (p / "libascendcl.so").is_file():
                cann_lib = p

    if cann_inc is None or cann_lib is None:
        return None
    return atb_inc, atb_lib, cann_inc, cann_lib


def build_atb_lcoc_library(output_path: str | Path | None = None) -> str | None:
    """Compile the offline ATB LCOC C++ shim into a shared library if possible."""
    if output_path is not None:
        target = Path(output_path)
    else:
        env_so = os.environ.get("H3_NPU_ATB_LCOC_SO", "").strip()
        if env_so:
            target = Path(env_so)
        else:
            target = Path(tempfile.gettempdir()) / f"libh3_atb_lcoc_{_SRC_HASH}.so"

    if target.is_file() and not target.is_symlink() and target.stat().st_size > 0:
        return str(target)

    paths = _resolve_atb_paths()
    if paths is None:
        return None
    gxx = shutil.which("g++")
    if not gxx:
        return None

    atb_inc, atb_lib, cann_inc, cann_lib = paths
    target.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_cpp = target.parent / f".{target.name}.{pid}.cpp"
    tmp_so = target.parent / f".{target.name}.{pid}.so"
    try:
        tmp_cpp.write_text(_ATB_LCOC_CPP_SRC, encoding="utf-8")
        cmd = [
            gxx,
            "-O3",
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            f"-I{atb_inc}",
            f"-I{cann_inc}",
            str(tmp_cpp),
            f"-L{atb_lib}",
            f"-L{cann_lib}",
            f"-Wl,-rpath,{atb_lib}:{cann_lib}",
            "-latb",
            "-llcal",
            "-lasdops",
            "-lascendcl",
            "-o",
            str(tmp_so),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        if res.returncode != 0 or not tmp_so.is_file():
            logger.warning(
                "MiniMax H3 ATB LCOC build failed (rc=%d): %s",
                res.returncode,
                (res.stderr or res.stdout)[-500:],
            )
            return None
        os.replace(tmp_so, target)
        return str(target)
    except Exception as exc:
        logger.warning("MiniMax H3 ATB LCOC build error: %s", exc)
        return None
    finally:
        for p in (tmp_cpp, tmp_so):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    i64 = ctypes.c_int64
    u64 = ctypes.c_uint64
    cp = ctypes.c_char_p

    lib.atb_lcoc_create_ctx.argtypes = [vp, ctypes.POINTER(i32)]
    lib.atb_lcoc_create_ctx.restype = vp
    lib.atb_lcoc_set_stream.argtypes = [vp, vp]
    lib.atb_lcoc_set_stream.restype = i32
    lib.atb_lcoc_destroy_ctx.argtypes = [vp]
    lib.atb_lcoc_destroy_ctx.restype = None

    lib.atb_lcoc_create_ag_linear.argtypes = [i32, i32, i32, cp, ctypes.POINTER(i32)]
    lib.atb_lcoc_create_ag_linear.restype = vp
    lib.atb_lcoc_destroy_op.argtypes = [vp]
    lib.atb_lcoc_destroy_op.restype = None

    lib.atb_lcoc_setup_2in1out.argtypes = [
        vp,
        vp,
        vp,
        i64,
        i64,
        vp,
        i64,
        i64,
        i32,
        vp,
        i64,
        i64,
        ctypes.POINTER(u64),
    ]
    lib.atb_lcoc_setup_2in1out.restype = i32

    lib.atb_lcoc_exec_2in1out.argtypes = [
        vp,
        vp,
        vp,
        i64,
        i64,
        vp,
        i64,
        i64,
        i32,
        vp,
        i64,
        i64,
        vp,
        u64,
    ]
    lib.atb_lcoc_exec_2in1out.restype = i32
    return lib


def load_atb_lcoc_lib() -> ctypes.CDLL | None:
    """Load (and lazily compile if needed) the ATB LCOC shared library."""
    global _LOADED_LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LOADED_LIB
    _LOAD_ATTEMPTED = True
    so_path = build_atb_lcoc_library()
    if not so_path:
        return None
    try:
        lib = ctypes.CDLL(so_path)
        _LOADED_LIB = _configure_lib_signatures(lib)
    except Exception as exc:
        logger.warning("MiniMax H3 ATB LCOC load failed (%s): %s", so_path, exc)
        _LOADED_LIB = None
    return _LOADED_LIB


class AtbLcocRunner:
    """Single-stream cached ATB LCOC ``ALL_GATHER_LINEAR`` runner for TP=2.

    Shares one ``atb::Context`` across the process and caches a small bounded
    number of ``atb::Operation`` handles keyed by ``(op_tag, m_local, k, n, w_nz)``
    so all 50 DiT layers reuse just 2 handles (QKV + FC1) with zero per-layer
    re-setup and bounded HBM footprint.
    """

    def __init__(
        self,
        *,
        lib: ctypes.CDLL,
        rank: int,
        world_size: int,
        comm_domain: str = "0",
        max_cached_ops: int = 4,
    ) -> None:
        self._lib = lib
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._comm_domain_bytes = str(comm_domain).encode("utf-8")
        self._max_cached_ops = max(2, int(max_cached_ops))
        self._ctx: int | None = None
        self._last_stream: int = 0
        self._ops: OrderedDict[tuple[str, int, int, int, int], tuple[int, int]] = OrderedDict()
        self._ws_buf: torch.Tensor | None = None
        self._closed: bool = False
        self._failed_keys: set[tuple[str, int, int, int, int]] = set()
        atexit.register(self.close)

    def _ensure_ctx(self, stream_ptr: int) -> int | None:
        if self._closed:
            return None
        if self._ctx is None:
            st = ctypes.c_int(0)
            ctx = self._lib.atb_lcoc_create_ctx(ctypes.c_void_p(stream_ptr), ctypes.byref(st))
            if not ctx or st.value != 0:
                logger.warning("MiniMax H3 ATB LCOC CreateContext failed: st=%d", st.value)
                return None
            self._ctx = int(ctx)
            self._last_stream = stream_ptr
            return self._ctx
        if stream_ptr != self._last_stream:
            st = int(self._lib.atb_lcoc_set_stream(ctypes.c_void_p(self._ctx), ctypes.c_void_p(stream_ptr)))
            if st != 0:
                logger.warning("MiniMax H3 ATB LCOC SetExecuteStream failed: st=%d", st)
                return None
            self._last_stream = stream_ptr
        return self._ctx

    def _get_or_create_op(
        self,
        key: tuple[str, int, int, int, int],
        ctx: int,
        x_sp: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[int, int] | None:
        cached = self._ops.get(key)
        if cached is not None:
            self._ops.move_to_end(key)
            return cached
        if key in self._failed_keys:
            return None

        _, m_local, k, n, w_nz = key
        m_total = m_local * self._world_size
        st = ctypes.c_int(0)
        op = self._lib.atb_lcoc_create_ag_linear(
            self._rank,
            self._world_size,
            1,  # transWeight=True: weight is [N, K]
            self._comm_domain_bytes,
            ctypes.byref(st),
        )
        if not op or st.value != 0:
            logger.warning("MiniMax H3 ATB LCOC CreateOperation(%s) failed: st=%d", key, st.value)
            self._failed_keys.add(key)
            return None

        ws_sz = ctypes.c_uint64(0)
        st2 = int(
            self._lib.atb_lcoc_setup_2in1out(
                ctypes.c_void_p(ctx),
                ctypes.c_void_p(int(op)),
                ctypes.c_void_p(x_sp.data_ptr()),
                m_local,
                k,
                ctypes.c_void_p(weight.data_ptr()),
                n,
                k,
                w_nz,
                ctypes.c_void_p(out.data_ptr()),
                m_total,
                n,
                ctypes.byref(ws_sz),
            )
        )
        if st2 != 0:
            logger.warning("MiniMax H3 ATB LCOC Setup(%s) failed: st=%d", key, st2)
            self._lib.atb_lcoc_destroy_op(ctypes.c_void_p(int(op)))
            self._failed_keys.add(key)
            return None

        while len(self._ops) >= self._max_cached_ops:
            _, (old_op, _) = self._ops.popitem(last=False)
            self._lib.atb_lcoc_destroy_op(ctypes.c_void_p(old_op))

        entry = (int(op), int(ws_sz.value))
        self._ops[key] = entry
        return entry

    def all_gather_linear(
        self,
        x_sp: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        *,
        op_tag: str,
        is_nz: bool,
    ) -> bool:
        """Execute ``out = AllGather(x_sp) @ weight.T`` on the active NPU stream."""
        import torch

        if (
            self._closed
            or x_sp.ndim != 2
            or weight.ndim != 2
            or out.ndim != 2
            or x_sp.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or not x_sp.is_contiguous()
            or not out.is_contiguous()
        ):
            return False

        m_local, k = int(x_sp.shape[0]), int(x_sp.shape[1])
        n, wk = int(weight.shape[0]), int(weight.shape[1])
        m_total = m_local * self._world_size
        if wk != k or int(out.shape[0]) != m_total or int(out.shape[1]) != n:
            return False

        npu_mod = getattr(torch, "npu", None)
        if npu_mod is None or not callable(getattr(npu_mod, "current_stream", None)):
            return False
        stream_ptr = int(npu_mod.current_stream().npu_stream)
        if stream_ptr == 0:
            return False

        ctx = self._ensure_ctx(stream_ptr)
        if ctx is None:
            return False

        w_nz = 2 if is_nz else 0
        key = (op_tag, m_local, k, n, w_nz)
        entry = self._get_or_create_op(key, ctx, x_sp, weight, out)
        if entry is None:
            return False
        op_ptr, ws_size = entry

        ws_ptr = 0
        if ws_size > 0:
            if (
                self._ws_buf is None
                or self._ws_buf.device != x_sp.device
                or int(self._ws_buf.numel()) < ws_size
            ):
                self._ws_buf = torch.empty(ws_size, dtype=torch.uint8, device=x_sp.device)
            ws_ptr = int(self._ws_buf.data_ptr())

        rc = int(
            self._lib.atb_lcoc_exec_2in1out(
                ctypes.c_void_p(ctx),
                ctypes.c_void_p(op_ptr),
                ctypes.c_void_p(x_sp.data_ptr()),
                m_local,
                k,
                ctypes.c_void_p(weight.data_ptr()),
                n,
                k,
                w_nz,
                ctypes.c_void_p(out.data_ptr()),
                m_total,
                n,
                ctypes.c_void_p(ws_ptr),
                ws_size,
            )
        )
        if rc != 0:
            logger.warning("MiniMax H3 ATB LCOC Execute(%s) failed: rc=%d; falling back", key, rc)
            self._failed_keys.add(key)
            return False
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _, (op_ptr, _) in list(self._ops.items()):
            try:
                self._lib.atb_lcoc_destroy_op(ctypes.c_void_p(op_ptr))
            except Exception:
                pass
        self._ops.clear()
        if self._ctx is not None:
            try:
                self._lib.atb_lcoc_destroy_ctx(ctypes.c_void_p(self._ctx))
            except Exception:
                pass
            self._ctx = None
        self._ws_buf = None


def create_atb_lcoc_runner(
    *,
    rank: int,
    world_size: int,
    comm_domain: str | None = None,
) -> AtbLcocRunner | None:
    """Create an ``AtbLcocRunner`` if TP=2 and ATB LCOC library loads cleanly."""
    if int(world_size) != 2:
        return None
    lib = load_atb_lcoc_lib()
    if lib is None:
        return None
    domain = comm_domain if comm_domain is not None else os.environ.get("H3_NPU_ATB_LCOC_DOMAIN", "0").strip() or "0"
    return AtbLcocRunner(lib=lib, rank=int(rank), world_size=int(world_size), comm_domain=domain)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        built = build_atb_lcoc_library(sys.argv[2])
        if built:
            print(built)
            raise SystemExit(0)
        raise SystemExit(1)

