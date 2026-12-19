# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) pure 40-AIV VAE decoder kernel wrappers.

Loads a pre-built ``libh3_vae_fast_ops.so`` (compiled offline from
``h3_vae_fast_ops.cpp`` via ``bisheng -x asc --npu-arch=dav-2201``) exporting
three NPUGraph-capturable 40-AIV launchers for the MiniMax-H3-Image 24-layer
ViT2D VAE decoder:

  1. ``run_h3_vae_qkv_norm_rope_bnsd`` — fused per-head ``[B, S, H, 3*64]`` ->
     affine-free FP32 QK-RMSNorm + NeoX split-half RoPE -> contiguous BNSD Q/K/V.
  2. ``run_h3_vae_res_scale_rmsnorm`` — fused residual-scale-add + next RMSNorm
     (plus standalone RMSNorm and standalone residual-scale modes; in-place
     ``x_out == x`` safe).
  3. ``run_h3_vae_swiglu`` — exact IEEE-754 FP32 SwiGLU over ``[N, 2*INNER]``.

Falls back cleanly (returning ``False`` with zero side effects) whenever the
library, target architecture, or tensor invariants are not met.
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

_QKV_DIM = 64
_QKV_MAX_H = 64
_RN_MAX_D = 2048


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_VAE_FAST_CCE_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_vae_fast_ops.so"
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
            logger.info("H3 VAE Fast Ops (DAV_2201): libh3_vae_fast_ops.so not found; using PyTorch/CANN fallback.")
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))

            lib.h3_vae_qkv_norm_rope_bnsd_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # qkv
                ctypes.c_void_p,  # cos
                ctypes.c_void_p,  # sin
                ctypes.c_void_p,  # q_out
                ctypes.c_void_p,  # k_out
                ctypes.c_void_p,  # v_out
                ctypes.c_int32,   # B
                ctypes.c_int32,   # S
                ctypes.c_int32,   # H
                ctypes.c_int32,   # D
                ctypes.c_int32,   # D_rot
                ctypes.c_int32,   # rope_is_fp32
                ctypes.c_float,   # eps
            ]
            lib.h3_vae_qkv_norm_rope_bnsd_launch.restype = ctypes.c_int

            lib.h3_vae_res_scale_rmsnorm_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # y (nullable)
                ctypes.c_void_p,  # scale (nullable if y is None)
                ctypes.c_void_p,  # gamma (nullable if norm_out is None)
                ctypes.c_void_p,  # x_out (nullable if y is None; may alias x)
                ctypes.c_void_p,  # norm_out (nullable)
                ctypes.c_int32,   # N
                ctypes.c_int32,   # DIM
                ctypes.c_int32,   # scale_is_fp32
                ctypes.c_int32,   # gamma_is_fp32
                ctypes.c_float,   # eps
            ]
            lib.h3_vae_res_scale_rmsnorm_launch.restype = ctypes.c_int

            bias_fn = getattr(lib, "h3_vae_res_scale_rmsnorm_bias_launch", None)
            if bias_fn is not None:
                bias_fn.argtypes = [
                    ctypes.c_void_p,  # stream
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y (nullable)
                    ctypes.c_void_p,  # y_bias (nullable)
                    ctypes.c_void_p,  # scale (nullable if y is None)
                    ctypes.c_void_p,  # gamma (nullable if norm_out is None)
                    ctypes.c_void_p,  # x_out (nullable if y is None; may alias x)
                    ctypes.c_void_p,  # norm_out (nullable)
                    ctypes.c_int32,   # N
                    ctypes.c_int32,   # DIM
                    ctypes.c_int32,   # bias_is_fp32
                    ctypes.c_int32,   # scale_is_fp32
                    ctypes.c_int32,   # gamma_is_fp32
                    ctypes.c_float,   # eps
                ]
                bias_fn.restype = ctypes.c_int

            lib.h3_vae_swiglu_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # proj
                ctypes.c_void_p,  # out
                ctypes.c_int32,   # N
                ctypes.c_int32,   # INNER
            ]
            lib.h3_vae_swiglu_launch.restype = ctypes.c_int

            _LIB_HANDLE = lib
            logger.info("H3 VAE Fast Ops (DAV_2201): loaded %s (y_bias=%s)", lib_path, bias_fn is not None)
            return _LIB_HANDLE
        except Exception as exc:
            logger.warning(
                "H3 VAE Fast Ops (DAV_2201): failed loading %s (%s: %s); falling back.",
                lib_path,
                type(exc).__name__,
                exc,
            )
            _LIB_FAILED = True
            return None


def _is_aligned_32(tensor: torch.Tensor | None) -> bool:
    return tensor is None or (int(tensor.data_ptr()) & 31) == 0


def _param_fp32_flag(tensor: torch.Tensor | None) -> int:
    if tensor is None:
        return 0
    if tensor.dtype == torch.bfloat16:
        return 0
    if tensor.dtype == torch.float32:
        return 1
    return -1


def has_h3_vae_fast_ops(device: torch.device) -> bool:
    """Return whether the DAV_2201 VAE shared library is available for ``device``."""
    return _is_supported_npu_device(device) and _load_library() is not None


def has_h3_vae_res_scale_rmsnorm_bias(device: torch.device) -> bool:
    """Return whether ``h3_vae_res_scale_rmsnorm_bias_launch`` is exported by the loaded library."""
    if not _is_supported_npu_device(device):
        return False
    lib = _load_library()
    return lib is not None and getattr(lib, "h3_vae_res_scale_rmsnorm_bias_launch", None) is not None


def run_h3_vae_qkv_norm_rope_bnsd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> bool:
    """Launch DAV_2201 40-AIV fused QKV -> QK-RMSNorm + NeoX RoPE -> BNSD."""
    dev = qkv.device
    if not _is_supported_npu_device(dev):
        return False
    lib = _load_library()
    if lib is None:
        return False

    if qkv.ndim != 4 or q_out.ndim != 4 or k_out.ndim != 4 or v_out.ndim != 4:
        return False
    b, s, h, three_d = (int(v) for v in qkv.shape)
    if three_d != 3 * _QKV_DIM or h <= 0 or h > _QKV_MAX_H or b < 0 or s < 0:
        return False
    expected_out = (b, h, s, _QKV_DIM)
    if tuple(q_out.shape) != expected_out or tuple(k_out.shape) != expected_out or tuple(v_out.shape) != expected_out:
        return False

    if cos.shape != sin.shape or cos.dtype != sin.dtype:
        return False
    rope_is_fp32 = _param_fp32_flag(cos)
    if rope_is_fp32 < 0:
        return False
    d_rot = int(cos.shape[-1])
    if d_rot <= 0 or d_rot > _QKV_DIM or (d_rot % 16) != 0:
        return False
    if cos.ndim == 4:
        if tuple(cos.shape) != (1, s, 1, d_rot):
            return False
    elif cos.ndim == 2:
        if tuple(cos.shape) != (s, d_rot):
            return False
    else:
        return False

    if (
        qkv.dtype != torch.bfloat16
        or q_out.dtype != torch.bfloat16
        or k_out.dtype != torch.bfloat16
        or v_out.dtype != torch.bfloat16
        or cos.device != dev
        or sin.device != dev
        or q_out.device != dev
        or k_out.device != dev
        or v_out.device != dev
        or not (
            qkv.is_contiguous()
            and cos.is_contiguous()
            and sin.is_contiguous()
            and q_out.is_contiguous()
            and k_out.is_contiguous()
            and v_out.is_contiguous()
        )
        or not (
            _is_aligned_32(qkv)
            and _is_aligned_32(cos)
            and _is_aligned_32(sin)
            and _is_aligned_32(q_out)
            and _is_aligned_32(k_out)
            and _is_aligned_32(v_out)
        )
    ):
        return False

    if b == 0 or s == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_vae_qkv_norm_rope_bnsd_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(qkv.data_ptr())),
            ctypes.c_void_p(int(cos.data_ptr())),
            ctypes.c_void_p(int(sin.data_ptr())),
            ctypes.c_void_p(int(q_out.data_ptr())),
            ctypes.c_void_p(int(k_out.data_ptr())),
            ctypes.c_void_p(int(v_out.data_ptr())),
            ctypes.c_int32(b),
            ctypes.c_int32(s),
            ctypes.c_int32(h),
            ctypes.c_int32(_QKV_DIM),
            ctypes.c_int32(d_rot),
            ctypes.c_int32(rope_is_fp32),
            ctypes.c_float(float(eps)),
        )
    )
    if rc != 0:
        logger.warning("H3 VAE Fast Ops (DAV_2201): qkv_norm_rope_bnsd rc=%d; falling back.", rc)
        return False
    return True


def run_h3_vae_res_scale_rmsnorm(
    x: torch.Tensor,
    y: torch.Tensor | None,
    scale: torch.Tensor | None,
    gamma: torch.Tensor | None,
    x_out: torch.Tensor | None,
    norm_out: torch.Tensor | None,
    *,
    eps: float = 1e-5,
    y_bias: torch.Tensor | None = None,
) -> bool:
    """Launch DAV_2201 40-AIV fused residual+scale+RMSNorm (or standalone mode).

    Supported modes:
      - Fused: ``y is not None`` and ``norm_out is not None`` (requires ``scale``, ``x_out``, ``gamma``)
      - Standalone RMSNorm: ``y is None`` and ``norm_out is not None`` (requires ``gamma``)
      - Standalone residual+scale: ``y is not None`` and ``norm_out is None`` (requires ``scale``, ``x_out``)
      - Optional ``y_bias`` (1D ``[DIM]`` BF16/FP32, requires ``y is not None``): computes
        ``x_out = x + (y + y_bias) * scale`` in FP32 with zero extra kernel launches.

    In-place ``x_out is x`` (same data_ptr) is 100% supported and race-free.
    """
    dev = x.device
    if not _is_supported_npu_device(dev):
        return False
    lib = _load_library()
    if lib is None:
        return False

    has_y = y is not None
    has_norm = norm_out is not None
    has_bias = y_bias is not None
    if not has_y and not has_norm:
        return False
    if has_bias and not has_y:
        return False
    bias_fn = getattr(lib, "h3_vae_res_scale_rmsnorm_bias_launch", None) if has_bias else None
    if has_bias and bias_fn is None:
        return False
    if x.ndim < 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or not _is_aligned_32(x):
        return False

    dim = int(x.shape[-1])
    if dim <= 0 or dim > _RN_MAX_D or (dim % 64) != 0:
        return False
    n = int(x.numel() // dim)
    if n < 0:
        return False

    bias_is_fp32 = 0
    if has_bias:
        bias_is_fp32 = _param_fp32_flag(y_bias)
        if (
            bias_is_fp32 < 0
            or y_bias.shape != (dim,)
            or y_bias.device != dev
            or not y_bias.is_contiguous()
            or not _is_aligned_32(y_bias)
        ):
            return False

    scale_is_fp32 = 0
    if has_y:
        if scale is None or x_out is None:
            return False
        scale_is_fp32 = _param_fp32_flag(scale)
        if (
            scale_is_fp32 < 0
            or y.shape != x.shape
            or x_out.shape != x.shape
            or scale.shape != (dim,)
            or y.dtype != torch.bfloat16
            or x_out.dtype != torch.bfloat16
            or y.device != dev
            or scale.device != dev
            or x_out.device != dev
            or not (y.is_contiguous() and scale.is_contiguous() and x_out.is_contiguous())
            or not (_is_aligned_32(y) and _is_aligned_32(scale) and _is_aligned_32(x_out))
        ):
            return False

    gamma_is_fp32 = 0
    if has_norm:
        if gamma is None or norm_out is None:
            return False
        gamma_is_fp32 = _param_fp32_flag(gamma)
        if (
            gamma_is_fp32 < 0
            or norm_out.shape != x.shape
            or gamma.shape != (dim,)
            or norm_out.dtype != torch.bfloat16
            or gamma.device != dev
            or norm_out.device != dev
            or not (gamma.is_contiguous() and norm_out.is_contiguous())
            or not (_is_aligned_32(gamma) and _is_aligned_32(norm_out))
        ):
            return False

    if n == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    if has_bias:
        assert bias_fn is not None and y_bias is not None
        rc = int(
            bias_fn(
                ctypes.c_void_p(int(stream)),
                ctypes.c_void_p(int(x.data_ptr())),
                ctypes.c_void_p(0 if y is None else int(y.data_ptr())),
                ctypes.c_void_p(int(y_bias.data_ptr())),
                ctypes.c_void_p(0 if scale is None else int(scale.data_ptr())),
                ctypes.c_void_p(0 if gamma is None else int(gamma.data_ptr())),
                ctypes.c_void_p(0 if x_out is None else int(x_out.data_ptr())),
                ctypes.c_void_p(0 if norm_out is None else int(norm_out.data_ptr())),
                ctypes.c_int32(n),
                ctypes.c_int32(dim),
                ctypes.c_int32(bias_is_fp32),
                ctypes.c_int32(scale_is_fp32),
                ctypes.c_int32(gamma_is_fp32),
                ctypes.c_float(float(eps)),
            )
        )
    else:
        rc = int(
            lib.h3_vae_res_scale_rmsnorm_launch(
                ctypes.c_void_p(int(stream)),
                ctypes.c_void_p(int(x.data_ptr())),
                ctypes.c_void_p(0 if y is None else int(y.data_ptr())),
                ctypes.c_void_p(0 if scale is None else int(scale.data_ptr())),
                ctypes.c_void_p(0 if gamma is None else int(gamma.data_ptr())),
                ctypes.c_void_p(0 if x_out is None else int(x_out.data_ptr())),
                ctypes.c_void_p(0 if norm_out is None else int(norm_out.data_ptr())),
                ctypes.c_int32(n),
                ctypes.c_int32(dim),
                ctypes.c_int32(scale_is_fp32),
                ctypes.c_int32(gamma_is_fp32),
                ctypes.c_float(float(eps)),
            )
        )
    if rc != 0:
        logger.warning("H3 VAE Fast Ops (DAV_2201): res_scale_rmsnorm rc=%d; falling back.", rc)
        return False
    return True


def run_h3_vae_swiglu(proj: torch.Tensor, out: torch.Tensor) -> bool:
    """Launch DAV_2201 40-AIV exact FP32 SwiGLU over ``[..., 2*INNER]``."""
    dev = proj.device
    if not _is_supported_npu_device(dev):
        return False
    lib = _load_library()
    if lib is None:
        return False

    if proj.ndim < 2 or out.ndim != proj.ndim:
        return False
    two_inner = int(proj.shape[-1])
    if two_inner <= 0 or (two_inner % 2) != 0:
        return False
    inner = two_inner // 2
    if inner < 64 or (inner % 64) != 0:
        return False
    if tuple(out.shape) != (*proj.shape[:-1], inner):
        return False

    if (
        proj.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or out.device != dev
        or not (proj.is_contiguous() and out.is_contiguous())
        or not (_is_aligned_32(proj) and _is_aligned_32(out))
    ):
        return False

    n = int(proj.numel() // two_inner)
    if n < 0:
        return False
    if n == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_vae_swiglu_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(proj.data_ptr())),
            ctypes.c_void_p(int(out.data_ptr())),
            ctypes.c_int32(n),
            ctypes.c_int32(inner),
        )
    )
    if rc != 0:
        logger.warning("H3 VAE Fast Ops (DAV_2201): swiglu rc=%d; falling back.", rc)
        return False
    return True


__all__ = [
    "has_h3_vae_fast_ops",
    "has_h3_vae_res_scale_rmsnorm_bias",
    "run_h3_vae_qkv_norm_rope_bnsd",
    "run_h3_vae_res_scale_rmsnorm",
    "run_h3_vae_swiglu",
]
