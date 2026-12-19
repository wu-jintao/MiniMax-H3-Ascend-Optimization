# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) pure 20-AIC BF16 FRACTAL_NZ GEMM wrapper.

Loads a pre-built ``libh3_fast_gemm_nz.so`` (compiled offline from
``h3_fast_gemm_nz.cpp`` via ``bisheng -x asc --npu-arch=dav-2201``) exporting
``h3_fast_gemm_nz_launch`` — a ``KERNEL_TYPE_AIC_ONLY`` (20 AIC, 0 AIV, 0 B
workspace, 0 FFTS sync) exact BF16 -> FP32 L0C -> BF16 (RNE) GEMM achieving
~257 TFLOP/s (95% peak) with ``0.000000`` max_abs vs ``F.linear(FRACTAL_NZ)``.

Used by Breakthrough A3 (``H3_NPU_FUSED_ROWPROJ_MOD=1``) on DiT AND Wave 13
VAE fast GEMMs (supporting arbitrary ``M >= 1``, including zero-pad VAE
``M = 8352 / 7569 / 7308``).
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


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_FAST_GEMM_NZ_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_fast_gemm_nz.so"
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


def _load_library() -> Any | None:
    global _LIB_HANDLE, _LIB_FAILED
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE
    if _LIB_FAILED:
        return None
    with _LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE
        if _LIB_FAILED:
            return None
        lib_path = _resolve_lib_path()
        if lib_path is None:
            logger.info("H3 Fast GEMM NZ (DAV_2201): libh3_fast_gemm_nz.so not found; falling back.")
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.h3_fast_gemm_nz_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x_bf16
                ctypes.c_void_p,  # w_nz_bf16
                ctypes.c_void_p,  # out_bf16
                ctypes.c_int32,   # M
                ctypes.c_int32,   # K
                ctypes.c_int32,   # N
            ]
            lib.h3_fast_gemm_nz_launch.restype = ctypes.c_int
            _LIB_HANDLE = lib
            logger.info("H3 Fast GEMM NZ (DAV_2201): loaded %s", lib_path)
            return _LIB_HANDLE
        except Exception as exc:
            logger.warning(
                "H3 Fast GEMM NZ (DAV_2201): failed loading %s (%s: %s); falling back.",
                lib_path,
                type(exc).__name__,
                exc,
            )
            _LIB_FAILED = True
            return None


def is_h3_fast_gemm_nz_available(device: torch.device) -> bool:
    """Return True iff ``libh3_fast_gemm_nz.so`` is loaded and supported on ``device``."""
    return _is_supported_npu_device(device) and _load_library() is not None


def run_h3_fast_gemm_nz(
    x_bf16: torch.Tensor,
    w_nz_bf16: torch.Tensor,
    out_bf16: torch.Tensor,
) -> bool:
    """Launch DAV_2201 pure 20-AIC BF16 FRACTAL_NZ GEMM ``out = x @ w_kn_nz``.

    Returns ``True`` on success, ``False`` if unavailable or ineligible so the
    caller can fall back cleanly.
    """
    dev = x_bf16.device
    if not _is_supported_npu_device(dev):
        return False
    lib = _load_library()
    if lib is None:
        return False

    if (
        x_bf16.ndim != 2
        or w_nz_bf16.ndim != 2
        or out_bf16.ndim != 2
        or x_bf16.dtype != torch.bfloat16
        or w_nz_bf16.dtype != torch.bfloat16
        or out_bf16.dtype != torch.bfloat16
        or w_nz_bf16.device != dev
        or out_bf16.device != dev
        or not (x_bf16.is_contiguous() and w_nz_bf16.is_contiguous() and out_bf16.is_contiguous())
    ):
        return False

    m_dim, k_dim = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    n_dim = int(out_bf16.shape[1])
    if (
        m_dim <= 0
        or k_dim <= 0
        or (k_dim % 128) != 0
        or k_dim > 65535
        or n_dim <= 0
        or (n_dim % 256) != 0
        or n_dim > 65535
        or tuple(w_nz_bf16.shape) != (k_dim, n_dim)
        or tuple(out_bf16.shape) != (m_dim, n_dim)
    ):
        return False

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_fast_gemm_nz_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x_bf16.data_ptr())),
            ctypes.c_void_p(int(w_nz_bf16.data_ptr())),
            ctypes.c_void_p(int(out_bf16.data_ptr())),
            ctypes.c_int32(m_dim),
            ctypes.c_int32(k_dim),
            ctypes.c_int32(n_dim),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fast GEMM NZ (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True
