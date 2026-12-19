# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) exact dense FlashAttention V10.1 wrapper.

Loads a pre-built ``libh3_fast_fa.so`` (compiled offline from ``h3_fast_fa.cpp``
into the private runtime directory by ``start-fast.sh`` via pre-installed
``bisheng --npu-arch=dav-2201``; V10.1 defaults: ``-DH3_FA_WS_K=2048
-DH3_FA_WS_SLOTS=2 -DH3_FA_VCG_REDUCE=0 -DH3_FA_STRIDED_VSUB=1
-DH3_FA_BALANCED_TAIL=1 -DH3_FA_HEAD_LOCAL_TAIL=1 -DH3_FA_L2_BYPASS_OUT=1``)
and dispatches direct-BSND exact dense non-causal FlashAttention on Ascend
910C/A3 (20 AIC + 40 AIV, 42.50 MiB L2-resident workspace, UB-resident FP32
online output accumulation, zero ``diag_matmul``, zero ``BNSD -> BSND``
transpose).

Falls back cleanly to ``mindiesd.layers._custom_ops.laser_attention`` whenever
the library, compiler, target architecture, or shape invariants are not met.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_LIB_HANDLE: Any = None
_LIB_FAILED = False
_WORKSPACE_BYTES: int = 0
_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_FAST_FA_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_fast_fa.so"
    if local_so.is_file():
        return local_so
    return None


def _is_supported_npu_device(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    try:
        import torch_npu  # noqa: F401

        name = str(torch.npu.get_device_name(device))
        # Atlas A3 (Ascend910_9362 / 9392 / 9382 / 9372) or Ascend910B (dav-c220)
        return "910_93" in name or "910B" in name or "910C" in name
    except Exception:
        return True


def _load_library() -> tuple[Any, int] | None:
    global _LIB_HANDLE, _LIB_FAILED, _WORKSPACE_BYTES
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE, _WORKSPACE_BYTES
    if _LIB_FAILED:
        return None
    with _LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE, _WORKSPACE_BYTES
        if _LIB_FAILED:
            return None
        lib_path = _resolve_lib_path()
        if lib_path is None:
            logger.info("H3 Fast FA (DAV_2201): libh3_fast_fa.so not found; using mindiesd.la fallback.")
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.h3_fast_fa_workspace_bytes.argtypes = []
            lib.h3_fast_fa_workspace_bytes.restype = ctypes.c_int64
            lib.h3_fast_fa_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # k
                ctypes.c_void_p,  # v
                ctypes.c_void_p,  # out_bsnd
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,   # heads
                ctypes.c_int32,   # s_q
                ctypes.c_int32,   # s_kv
                ctypes.c_int32,   # s_pad
                ctypes.c_float,   # sm_scale
            ]
            lib.h3_fast_fa_launch.restype = ctypes.c_int
            ws_bytes = int(lib.h3_fast_fa_workspace_bytes())
            if ws_bytes <= 0:
                raise RuntimeError(f"invalid workspace size {ws_bytes}")
            _LIB_HANDLE = lib
            _WORKSPACE_BYTES = ws_bytes
            logger.info(
                "H3 Fast FA (DAV_2201): loaded %s (L2-resident workspace=%.2f MiB)",
                lib_path,
                ws_bytes / (1024 * 1024),
            )
            return _LIB_HANDLE, _WORKSPACE_BYTES
        except Exception as exc:
            logger.warning("H3 Fast FA (DAV_2201): failed loading %s (%s: %s); falling back.", lib_path, type(exc).__name__, exc)
            _LIB_FAILED = True
            return None


def _get_workspace(device: torch.device, ws_bytes: int) -> torch.Tensor:
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, ws_bytes)
    ws = _WORKSPACES.get(key)
    if ws is None or ws.device != device or int(ws.numel()) < ws_bytes:
        ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
        _WORKSPACES[key] = ws
    return ws


def is_h3_fast_fa_available(device: torch.device) -> bool:
    """Return True iff ``libh3_fast_fa.so`` is loaded and supported on ``device``."""
    return _is_supported_npu_device(device) and _load_library() is not None


def run_h3_fast_fa_bsnd(
    q_bnsd: torch.Tensor,
    k_bnsd: torch.Tensor,
    v_bnsd: torch.Tensor,
    out_bsnd: torch.Tensor,
    *,
    s_q: int,
    s_kv: int,
    sm_scale: float,
) -> bool:
    """Launch DAV_2201 direct-BSND dense FlashAttention into ``out_bsnd``.

    Returns ``True`` on success, ``False`` if ineligible or unavailable so the
    caller cleanly falls back to ``mindiesd_ops.laser_attention``.
    """
    if not _is_supported_npu_device(q_bnsd.device):
        return False
    loaded = _load_library()
    if loaded is None:
        return False
    lib, ws_bytes = loaded

    if (
        q_bnsd.ndim != 4
        or k_bnsd.ndim != 4
        or v_bnsd.ndim != 4
        or out_bsnd.ndim != 3
        or q_bnsd.shape[0] != 1
        or q_bnsd.shape[3] != 128
        or k_bnsd.shape != q_bnsd.shape
        or v_bnsd.shape != q_bnsd.shape
    ):
        return False
    heads = int(q_bnsd.shape[1])
    s_pad = int(q_bnsd.shape[2])
    if (
        heads <= 0
        or heads > 4096
        or s_q <= 0
        or s_kv <= 0
        or s_q > s_pad
        or s_kv > s_pad
        or tuple(out_bsnd.shape) != (s_q, heads, 128)
        or q_bnsd.dtype != torch.bfloat16
        or k_bnsd.dtype != torch.bfloat16
        or v_bnsd.dtype != torch.float16
        or out_bsnd.dtype != torch.bfloat16
        or not (q_bnsd.is_contiguous() and k_bnsd.is_contiguous() and v_bnsd.is_contiguous() and out_bsnd.is_contiguous())
    ):
        return False

    ws = _get_workspace(q_bnsd.device, ws_bytes)
    stream = torch.npu.current_stream(q_bnsd.device).npu_stream
    rc = int(
        lib.h3_fast_fa_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(q_bnsd.data_ptr())),
            ctypes.c_void_p(int(k_bnsd.data_ptr())),
            ctypes.c_void_p(int(v_bnsd.data_ptr())),
            ctypes.c_void_p(int(out_bsnd.data_ptr())),
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int32(heads),
            ctypes.c_int32(int(s_q)),
            ctypes.c_int32(int(s_kv)),
            ctypes.c_int32(s_pad),
            ctypes.c_float(float(sm_scale)),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fast FA (DAV_2201): h3_fast_fa_launch returned rc=%d; falling back.", rc)
        return False
    return True
