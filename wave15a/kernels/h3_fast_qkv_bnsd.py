# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) pure 40-AIV QKV->BNSD + QK-Norm + RoPE wrapper.

Loads a pre-built ``libh3_fast_qkv_bnsd.so`` (compiled offline from
``h3_fast_qkv_bnsd.cpp`` via ``bisheng -x asc --npu-arch=dav-2201``) and
dispatches fused QKV -> QK-RMSNorm + Partial-96 NeoX RoPE + BNSD + FP16 V +
Zero-Pad directly on 40 AIV cores.

Falls back cleanly to Ascend-Triton ``fused_qkv_norm_rope_to_laser_bnsd``
whenever the library, target architecture, or tensor invariants are not met.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import threading
from typing import Any

import torch

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_LIB_HANDLE: Any = None
_LIB_FAILED = False
_S_BLK: int = 16
_HAS_SCALED_LAUNCH: bool = False


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_FAST_QKV_BNSD_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_fast_qkv_bnsd.so"
    if local_so.is_file():
        return local_so
    return None


def _is_supported_npu_device(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    try:
        import torch_npu  # noqa: F401

        name = str(torch.npu.get_device_name(device))
        return "910_93" in name or "910B" in name or "910C" in name
    except Exception:
        return True


def _load_library() -> tuple[Any, int] | None:
    global _LIB_HANDLE, _LIB_FAILED, _S_BLK, _HAS_SCALED_LAUNCH
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE, _S_BLK
    if _LIB_FAILED:
        return None
    with _LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE, _S_BLK
        if _LIB_FAILED:
            return None
        lib_path = _resolve_lib_path()
        if lib_path is None:
            logger.info("H3 Fast QKV-BNSD (DAV_2201): libh3_fast_qkv_bnsd.so not found; using Triton fallback.")
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            s_blk = 16
            if hasattr(lib, "h3_fast_qkv_bnsd_s_blk"):
                lib.h3_fast_qkv_bnsd_s_blk.argtypes = []
                lib.h3_fast_qkv_bnsd_s_blk.restype = ctypes.c_int32
                s_blk = int(lib.h3_fast_qkv_bnsd_s_blk())
                if s_blk <= 0:
                    raise RuntimeError(f"invalid s_blk {s_blk}")
            base_argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # qkv
                ctypes.c_void_p,  # q_weight
                ctypes.c_void_p,  # k_weight
                ctypes.c_void_p,  # rope_table
                ctypes.c_void_p,  # q_out
                ctypes.c_void_p,  # k_out
                ctypes.c_void_p,  # v_out
                ctypes.c_int32,   # heads
                ctypes.c_int32,   # s_in
                ctypes.c_int32,   # kv_seqlen
                ctypes.c_int32,   # s_pad
                ctypes.c_float,   # eps
            ]
            lib.h3_fast_qkv_bnsd_launch.argtypes = base_argtypes
            lib.h3_fast_qkv_bnsd_launch.restype = ctypes.c_int
            has_scaled = hasattr(lib, "h3_fast_qkv_bnsd_scaled_launch")
            if has_scaled:
                lib.h3_fast_qkv_bnsd_scaled_launch.argtypes = [*base_argtypes, ctypes.c_float]
                lib.h3_fast_qkv_bnsd_scaled_launch.restype = ctypes.c_int
            _LIB_HANDLE = lib
            _S_BLK = s_blk
            _HAS_SCALED_LAUNCH = has_scaled
            logger.info(
                "H3 Fast QKV-BNSD (DAV_2201): loaded %s (S_BLK=%d, scaled_launch=%s)",
                lib_path,
                s_blk,
                has_scaled,
            )
            return _LIB_HANDLE, _S_BLK
        except Exception as exc:
            logger.warning(
                "H3 Fast QKV-BNSD (DAV_2201): failed loading %s (%s: %s); falling back.",
                lib_path,
                type(exc).__name__,
                exc,
            )
            _LIB_FAILED = True
            return None


def is_h3_fast_qkv_bnsd_available(device: torch.device) -> bool:
    """Return True iff ``libh3_fast_qkv_bnsd.so`` is loaded and supported on ``device``."""
    return _is_supported_npu_device(device) and _load_library() is not None


def is_h3_fast_qkv_bnsd_scaled_available(device: torch.device) -> bool:
    """Return True iff ``h3_fast_qkv_bnsd_scaled_launch`` (zero-cycle ``q_scale`` fold) is available."""
    return _is_supported_npu_device(device) and _load_library() is not None and _HAS_SCALED_LAUNCH


def run_h3_fast_qkv_bnsd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    num_heads: int,
    kv_seqlen: int,
    eps: float,
    q_scale: float = 1.0,
) -> bool:
    """Launch DAV_2201 40-AIV fused QKV -> BNSD kernel.

    Returns ``True`` on success, ``False`` if unavailable or ineligible so the
    caller cleanly falls back to Ascend-Triton.
    """
    dev = qkv.device
    if not _is_supported_npu_device(dev):
        return False
    loaded = _load_library()
    if loaded is None:
        return False
    lib, s_blk = loaded

    if (
        qkv.ndim != 2
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or q_weight.shape != (128,)
        or k_weight.shape != (128,)
        or q_weight.dtype != torch.bfloat16
        or k_weight.dtype != torch.bfloat16
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
        or rope_table.ndim != 2
        or rope_table.shape[1] != 96
        or rope_table.dtype != torch.bfloat16
        or not rope_table.is_contiguous()
    ):
        return False

    heads = int(num_heads)
    s_in = int(qkv.shape[0])
    s_pad = int(q_out.shape[2])
    kv_len = int(kv_seqlen)
    if (
        heads <= 0
        or heads > 64
        or int(qkv.shape[1]) != 3 * heads * 128
        or s_in <= 0
        or (s_in % s_blk) != 0
        or kv_len <= 0
        or kv_len > s_in
        or s_pad < s_in
        or (s_pad % s_blk) != 0
        or int(rope_table.shape[0]) < s_in
        or tuple(q_out.shape) != (1, heads, s_pad, 128)
        or tuple(k_out.shape) != (1, heads, s_pad, 128)
        or tuple(v_out.shape) != (1, heads, s_pad, 128)
        or q_out.dtype != torch.bfloat16
        or k_out.dtype != torch.bfloat16
        or v_out.dtype != torch.float16
        or not (q_out.is_contiguous() and k_out.is_contiguous() and v_out.is_contiguous())
        or q_weight.device != dev
        or k_weight.device != dev
        or rope_table.device != dev
        or q_out.device != dev
        or k_out.device != dev
        or v_out.device != dev
    ):
        return False

    q_scale_f = float(q_scale)
    if q_scale_f != 1.0 and not _HAS_SCALED_LAUNCH:
        return False

    stream = torch.npu.current_stream(dev).npu_stream
    if q_scale_f != 1.0:
        rc = int(
            lib.h3_fast_qkv_bnsd_scaled_launch(
                ctypes.c_void_p(int(stream)),
                ctypes.c_void_p(int(qkv.data_ptr())),
                ctypes.c_void_p(int(q_weight.data_ptr())),
                ctypes.c_void_p(int(k_weight.data_ptr())),
                ctypes.c_void_p(int(rope_table.data_ptr())),
                ctypes.c_void_p(int(q_out.data_ptr())),
                ctypes.c_void_p(int(k_out.data_ptr())),
                ctypes.c_void_p(int(v_out.data_ptr())),
                ctypes.c_int32(heads),
                ctypes.c_int32(s_in),
                ctypes.c_int32(kv_len),
                ctypes.c_int32(s_pad),
                ctypes.c_float(float(eps)),
                ctypes.c_float(q_scale_f),
            )
        )
    else:
        rc = int(
            lib.h3_fast_qkv_bnsd_launch(
                ctypes.c_void_p(int(stream)),
                ctypes.c_void_p(int(qkv.data_ptr())),
                ctypes.c_void_p(int(q_weight.data_ptr())),
                ctypes.c_void_p(int(k_weight.data_ptr())),
                ctypes.c_void_p(int(rope_table.data_ptr())),
                ctypes.c_void_p(int(q_out.data_ptr())),
                ctypes.c_void_p(int(k_out.data_ptr())),
                ctypes.c_void_p(int(v_out.data_ptr())),
                ctypes.c_int32(heads),
                ctypes.c_int32(s_in),
                ctypes.c_int32(kv_len),
                ctypes.c_int32(s_pad),
                ctypes.c_float(float(eps)),
            )
        )
    if rc != 0:
        logger.warning_once("H3 Fast QKV-BNSD (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True
