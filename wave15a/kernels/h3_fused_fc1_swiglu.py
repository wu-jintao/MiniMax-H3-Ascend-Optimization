# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) MIX_AIC_1_2 fused FC1 GEMM + Bias + SwiGLU wrapper.

Loads a pre-built ``libh3_fused_fc1_swiglu.so`` (compiled offline from
``h3_fused_fc1_swiglu.cpp`` via ``bisheng -x asc --npu-arch=dav-2201``) and
computes exact ``silu(X @ W_gate [+ b_gate]) * (X @ W_up [+ b_up])`` in one
Cube+Vector kernel using a 2.5 MiB L2-resident ping-pong ring buffer (eliminating
intermediate ``[M, 2*N_out]`` HBM round-trips and the standalone ``npu_swiglu``
launch).

Wave 13 v2 extensions (100% backward compatible with Wave 12):
  - ``run_h3_fused_fc1_swiglu_region``: N-slice zero-double-read two-phase SP overlap.
  - ``run_h3_fused_fc1_swiglu_bias`` + ``interleave_fc1_bias``: VAE zero-pad arbitrary
    ``M >= 1`` (exact ``M % 16 == 0`` e.g. ``M = 8352`` and tail ``M = 7569 / 7308``)
    with optional interleaved BF16 bias added in FP32 before SwiGLU.

Expects ``W_nz`` in Ascend ``FRACTAL_NZ`` (format 29) layout produced from
``interleave_fc1_weight_kn(w_kn)`` where ``w_kn`` is ``[K, 2*N_out] = [gate | up]``.
Falls back cleanly whenever the library, target architecture, or tensor
invariants are not met.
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
_WORKSPACE_BYTES: int = 0
_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_FUSED_FC1_SWIGLU_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_fused_fc1_swiglu.so"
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
            logger.info(
                "H3 Fused FC1+SwiGLU (DAV_2201): libh3_fused_fc1_swiglu.so not found; falling back."
            )
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.h3_fused_fc1_swiglu_workspace_bytes.argtypes = []
            lib.h3_fused_fc1_swiglu_workspace_bytes.restype = ctypes.c_int64
            lib.h3_fused_fc1_swiglu_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x_bf16
                ctypes.c_void_p,  # w_nz_bf16
                ctypes.c_void_p,  # out_bf16
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,   # M
                ctypes.c_int32,   # K
                ctypes.c_int32,   # N_out
            ]
            lib.h3_fused_fc1_swiglu_launch.restype = ctypes.c_int

            region_fn = getattr(lib, "h3_fused_fc1_swiglu_region_launch", None)
            if region_fn is not None:
                region_fn.argtypes = [
                    ctypes.c_void_p,  # stream
                    ctypes.c_void_p,  # x_bf16
                    ctypes.c_void_p,  # w_nz_bf16
                    ctypes.c_void_p,  # out_bf16
                    ctypes.c_void_p,  # workspace
                    ctypes.c_int32,   # M_total
                    ctypes.c_int32,   # K
                    ctypes.c_int32,   # N_out
                    ctypes.c_int32,   # phase
                    ctypes.c_int32,   # split_nb
                    ctypes.c_int32,   # my_rank
                ]
                region_fn.restype = ctypes.c_int

            bias_fn = getattr(lib, "h3_fused_fc1_swiglu_bias_launch", None)
            if bias_fn is not None:
                bias_fn.argtypes = [
                    ctypes.c_void_p,  # stream
                    ctypes.c_void_p,  # x_bf16
                    ctypes.c_void_p,  # w_nz_bf16
                    ctypes.c_void_p,  # bias_bf16 (nullable)
                    ctypes.c_void_p,  # out_bf16
                    ctypes.c_void_p,  # workspace
                    ctypes.c_int32,   # M
                    ctypes.c_int32,   # K
                    ctypes.c_int32,   # N_out
                ]
                bias_fn.restype = ctypes.c_int

            ws_bytes = int(lib.h3_fused_fc1_swiglu_workspace_bytes())
            if ws_bytes <= 0:
                raise RuntimeError(f"invalid workspace size {ws_bytes}")
            _LIB_HANDLE = lib
            _WORKSPACE_BYTES = ws_bytes
            logger.info(
                "H3 Fused FC1+SwiGLU (DAV_2201): loaded %s (L2 ring workspace=%.2f MiB, region=%s, bias=%s)",
                lib_path,
                ws_bytes / (1024 * 1024),
                region_fn is not None,
                bias_fn is not None,
            )
            return _LIB_HANDLE, _WORKSPACE_BYTES
        except Exception as exc:
            logger.warning(
                "H3 Fused FC1+SwiGLU (DAV_2201): failed loading %s (%s: %s); falling back.",
                lib_path,
                type(exc).__name__,
                exc,
            )
            _LIB_FAILED = True
            return None


def _get_workspace(device: torch.device, ws_bytes: int) -> torch.Tensor:
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, ws_bytes)
    ws = _WORKSPACES.get(key)
    if ws is None or ws.device != device or int(ws.numel()) < ws_bytes:
        with torch.inference_mode(False), torch.no_grad():
            ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
        _WORKSPACES[key] = ws
    return ws


def is_h3_fused_fc1_swiglu_available(device: torch.device) -> bool:
    """Return True iff ``libh3_fused_fc1_swiglu.so`` is loaded and supported on ``device``."""
    return _is_supported_npu_device(device) and _load_library() is not None


def is_h3_fused_fc1_swiglu_region_available(device: torch.device) -> bool:
    """Return True iff the Wave 13 N-slice two-phase overlap launcher is available."""
    if not _is_supported_npu_device(device):
        return False
    loaded = _load_library()
    return loaded is not None and getattr(loaded[0], "h3_fused_fc1_swiglu_region_launch", None) is not None


def is_h3_fused_fc1_swiglu_bias_available(device: torch.device) -> bool:
    """Return True iff the Wave 13 arbitrary-M + interleaved BF16 bias launcher is available."""
    if not _is_supported_npu_device(device):
        return False
    loaded = _load_library()
    return loaded is not None and getattr(loaded[0], "h3_fused_fc1_swiglu_bias_launch", None) is not None


def interleave_fc1_weight_from_nk(w_nk: torch.Tensor) -> torch.Tensor:
    """Permute ``[2*N_out, K]`` (``[W_gate; W_up]``) into a fresh 2D ``[K, 2*N_out]``
    tensor with 256-col ``[128 gate | 128 up]`` super-blocks.

    Allocates a fresh 2D ``[K, 2*N_out]`` storage via 2D ``.t().contiguous()`` so
    Ascend ``torch_npu.npu_format_cast(..., 29)`` sees exact 2D ``base_sizes_ = [K, 2*N_out]``
    (never 3D/4D view metadata, which would trigger batched-NZ padding & layout mismatch).
    """
    if w_nk.ndim != 2:
        raise ValueError(f"Expected 2D [2*N_out, K] tensor, got shape={tuple(w_nk.shape)}")
    n2, k_dim = int(w_nk.shape[0]), int(w_nk.shape[1])
    if n2 <= 0 or (n2 % 256) != 0:
        raise ValueError(f"2*N_out must be a positive multiple of 256, got {n2}")
    n_out = n2 // 2
    num_blocks = n_out // 128
    w_nk_c = w_nk if w_nk.is_contiguous() else w_nk.contiguous()
    w_nk_inter = torch.empty((n2, k_dim), dtype=w_nk_c.dtype, device=w_nk_c.device)
    w_view = w_nk_inter.view(num_blocks, 2, 128, k_dim)
    w_view[:, 0].copy_(w_nk_c[:n_out].view(num_blocks, 128, k_dim))
    w_view[:, 1].copy_(w_nk_c[n_out:].view(num_blocks, 128, k_dim))
    w_kn_inter = w_nk_inter.t().contiguous()
    del w_nk_inter, w_view
    return w_kn_inter


def interleave_fc1_weight_kn(w_kn: torch.Tensor) -> torch.Tensor:
    """Permute ``[K, 2*N_out]`` (``[gate | up]``) into a fresh 2D ``[K, 2*N_out]``
    tensor with 256-col ``[128 gate | 128 up]`` super-blocks and exact 2D storage metadata."""
    if w_kn.ndim != 2:
        raise ValueError(f"Expected 2D [K, 2*N_out] tensor, got shape={tuple(w_kn.shape)}")
    k_dim, n2 = int(w_kn.shape[0]), int(w_kn.shape[1])
    if n2 <= 0 or (n2 % 256) != 0:
        raise ValueError(f"2*N_out must be a positive multiple of 256, got {n2}")
    n_out = n2 // 2
    num_blocks = n_out // 128
    out = torch.empty((k_dim, n2), dtype=w_kn.dtype, device=w_kn.device)
    out_view = out.view(k_dim, num_blocks, 2, 128)
    out_view[:, :, 0, :].copy_(w_kn[:, :n_out].reshape(k_dim, num_blocks, 128))
    out_view[:, :, 1, :].copy_(w_kn[:, n_out:].reshape(k_dim, num_blocks, 128))
    return out


def deinterleave_fc1_weight_kn(w_kn_interleaved: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`interleave_fc1_weight_kn` restoring a fresh 2D ``[K, 2*N_out]`` tensor."""
    if w_kn_interleaved.ndim != 2:
        raise ValueError(f"Expected 2D [K, 2*N_out] tensor, got shape={tuple(w_kn_interleaved.shape)}")
    k_dim, n2 = int(w_kn_interleaved.shape[0]), int(w_kn_interleaved.shape[1])
    if n2 <= 0 or (n2 % 256) != 0:
        raise ValueError(f"2*N_out must be a positive multiple of 256, got {n2}")
    n_out = n2 // 2
    num_blocks = n_out // 128
    out = torch.empty((k_dim, n2), dtype=w_kn_interleaved.dtype, device=w_kn_interleaved.device)
    blocks = w_kn_interleaved.reshape(k_dim, num_blocks, 2, 128)
    out[:, :n_out].copy_(blocks[:, :, 0, :].reshape(k_dim, n_out))
    out[:, n_out:].copy_(blocks[:, :, 1, :].reshape(k_dim, n_out))
    return out


def interleave_fc1_bias(bias: torch.Tensor) -> torch.Tensor:
    """Permute 1D ``[2*N_out]`` (``[b_gate | b_up]``) into 256-elem ``[128 gate_b | 128 up_b]`` blocks."""
    if bias.ndim != 1:
        raise ValueError(f"Expected 1D [2*N_out] bias tensor, got shape={tuple(bias.shape)}")
    n2 = int(bias.shape[0])
    if n2 <= 0 or (n2 % 256) != 0:
        raise ValueError(f"2*N_out must be a positive multiple of 256, got {n2}")
    n_out = n2 // 2
    num_blocks = n_out // 128
    b_c = bias if bias.is_contiguous() else bias.contiguous()
    out = torch.empty((n2,), dtype=b_c.dtype, device=b_c.device)
    view = out.view(num_blocks, 2, 128)
    view[:, 0].copy_(b_c[:n_out].view(num_blocks, 128))
    view[:, 1].copy_(b_c[n_out:].view(num_blocks, 128))
    return out


def run_h3_fused_fc1_swiglu(
    x_bf16: torch.Tensor,
    w_nz_bf16: torch.Tensor,
    out_bf16: torch.Tensor,
) -> bool:
    """Launch DAV_2201 MIX_AIC_1_2 fused BF16 FRACTAL_NZ FC1 GEMM + FP32 SwiGLU.

    Returns ``True`` on success, ``False`` if unavailable or ineligible so the
    caller can fall back cleanly.
    """
    dev = x_bf16.device
    if not _is_supported_npu_device(dev):
        return False
    loaded = _load_library()
    if loaded is None:
        return False
    lib, ws_bytes = loaded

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
    n_out = int(out_bf16.shape[1])
    if (
        m_dim <= 0
        or k_dim <= 0
        or (k_dim % 128) != 0
        or k_dim > 65535
        or n_out <= 0
        or (n_out % 128) != 0
        or (2 * n_out) > 65535
        or tuple(w_nz_bf16.shape) != (k_dim, 2 * n_out)
        or tuple(out_bf16.shape) != (m_dim, n_out)
    ):
        return False

    ws = _get_workspace(dev, ws_bytes)
    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_fused_fc1_swiglu_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x_bf16.data_ptr())),
            ctypes.c_void_p(int(w_nz_bf16.data_ptr())),
            ctypes.c_void_p(int(out_bf16.data_ptr())),
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int32(m_dim),
            ctypes.c_int32(k_dim),
            ctypes.c_int32(n_out),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fused FC1+SwiGLU (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True


def run_h3_fused_fc1_swiglu_bias(
    x_bf16: torch.Tensor,
    w_nz_bf16: torch.Tensor,
    bias_inter_bf16: torch.Tensor | None,
    out_bf16: torch.Tensor,
) -> bool:
    """Launch DAV_2201 MIX_AIC_1_2 fused FC1 GEMM + optional interleaved BF16 bias + FP32 SwiGLU.

    Supports arbitrary ``M >= 1`` (exact ``M % 16 == 0`` such as VAE ``M = 8352`` as well as
    non-16 tail batches ``M = 7569 / 7308``) with zero out-of-bounds DMA.
    """
    dev = x_bf16.device
    if not _is_supported_npu_device(dev):
        return False
    loaded = _load_library()
    if loaded is None:
        return False
    lib, ws_bytes = loaded
    bias_fn = getattr(lib, "h3_fused_fc1_swiglu_bias_launch", None)
    if bias_fn is None:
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
    n_out = int(out_bf16.shape[1])
    if (
        m_dim <= 0
        or k_dim <= 0
        or (k_dim % 128) != 0
        or k_dim > 65535
        or n_out <= 0
        or (n_out % 128) != 0
        or (2 * n_out) > 65535
        or tuple(w_nz_bf16.shape) != (k_dim, 2 * n_out)
        or tuple(out_bf16.shape) != (m_dim, n_out)
    ):
        return False

    if bias_inter_bf16 is not None:
        if (
            bias_inter_bf16.ndim != 1
            or tuple(bias_inter_bf16.shape) != (2 * n_out,)
            or bias_inter_bf16.dtype != torch.bfloat16
            or bias_inter_bf16.device != dev
            or not bias_inter_bf16.is_contiguous()
        ):
            return False

    ws = _get_workspace(dev, ws_bytes)
    stream = torch.npu.current_stream(dev).npu_stream
    b_ptr = 0 if bias_inter_bf16 is None else int(bias_inter_bf16.data_ptr())
    rc = int(
        bias_fn(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x_bf16.data_ptr())),
            ctypes.c_void_p(int(w_nz_bf16.data_ptr())),
            ctypes.c_void_p(b_ptr),
            ctypes.c_void_p(int(out_bf16.data_ptr())),
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int32(m_dim),
            ctypes.c_int32(k_dim),
            ctypes.c_int32(n_out),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fused FC1+SwiGLU Bias (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True


def run_h3_fused_fc1_swiglu_region(
    x_bf16: torch.Tensor,
    w_nz_bf16: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    m_total: int,
    phase: int,
    split_nb: int,
    my_rank: int,
) -> bool:
    """Launch DAV_2201 N-slice zero-double-read two-phase SP overlapped FC1+SwiGLU.

    - ``phase == 1``: ``x_bf16`` is local ``x_sp`` ``[m_total // 2, K]``; writes global full
      128-row local tiles for ``nb in [0, split_nb)`` into ``out_bf16`` ``[m_total, N_out]``.
    - ``phase == 2``: ``x_bf16`` is gathered ``ag_x_full`` ``[m_total, K]``; completes
      remaining M-tiles for ``nb in [0, split_nb)`` (L2 hit on ``W``) then sweeps all
      M-tiles for ``nb in [split_nb, N_out // 128)``.
    """
    dev = x_bf16.device
    if not _is_supported_npu_device(dev):
        return False
    loaded = _load_library()
    if loaded is None:
        return False
    lib, ws_bytes = loaded
    region_fn = getattr(lib, "h3_fused_fc1_swiglu_region_launch", None)
    if region_fn is None:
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

    m_tot = int(m_total)
    ph = int(phase)
    s_nb = int(split_nb)
    rk = int(my_rank)
    x_rows, k_dim = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    n_out = int(out_bf16.shape[1])
    expected_x_rows = (m_tot // 2) if ph == 1 else m_tot
    if (
        m_tot < 256
        or (m_tot % 128) != 0
        or ph not in (1, 2)
        or rk not in (0, 1)
        or x_rows != expected_x_rows
        or k_dim <= 0
        or (k_dim % 128) != 0
        or k_dim > 65535
        or n_out <= 0
        or (n_out % 128) != 0
        or (2 * n_out) > 65535
        or s_nb < 0
        or s_nb > (n_out // 128)
        or tuple(w_nz_bf16.shape) != (k_dim, 2 * n_out)
        or tuple(out_bf16.shape) != (m_tot, n_out)
    ):
        return False

    ws = _get_workspace(dev, ws_bytes)
    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        region_fn(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x_bf16.data_ptr())),
            ctypes.c_void_p(int(w_nz_bf16.data_ptr())),
            ctypes.c_void_p(int(out_bf16.data_ptr())),
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int32(m_tot),
            ctypes.c_int32(k_dim),
            ctypes.c_int32(n_out),
            ctypes.c_int32(ph),
            ctypes.c_int32(s_nb),
            ctypes.c_int32(rk),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fused FC1+SwiGLU Region (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True
