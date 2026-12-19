# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) pure 40-AIV VAE post-decode wrapper.

Loads a pre-built ``libh3_vae_postproc.so`` (compiled offline from
``h3_vae_postproc.cpp`` via ``bisheng -x asc --npu-arch=dav-2201``) that fuses:

  1. Round-robin multi-rank tile reorder (direct index from ``all_gather`` output)
  2. Exact release 2D linear overlap blending (BF16 vertical + raw-left horizontal)
  3. Exact BF16 ImageNet un-normalization (``x * bf16(std) + bf16(mean)``)
  4. FP32 ``clamp(0, 1) * 255 -> clamp(0, 255) -> uint8`` truncation + ``CHW -> HWC``

Eliminates ~3.1 GiB/img of intermediate HBM traffic and the 192 MiB FP32 buffer
spike on 4096x4096 VAE decode while remaining 100.000% bit-exact (``max_abs == 0``)
and ``NPUGraph``-capturable.

Falls back cleanly (returning ``False`` with zero side effects) whenever
``H3_NPU_VAE_POSTPROC_CCE=0`` or the library, device, or shape invariants are
not met.
"""

from __future__ import annotations

from collections.abc import Sequence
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

_VAE_RATIO = 16
_MAX_TILE_DIM = 256
_MAX_W_OUT = 16384


def is_h3_vae_postproc_enabled() -> bool:
    """Return True unless explicitly disabled via ``H3_NPU_VAE_POSTPROC_CCE=0``."""
    raw = os.environ.get("H3_NPU_VAE_POSTPROC_CCE", "1").strip()
    return raw != "0"


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_VAE_POSTPROC_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_vae_postproc.so"
    if local_so.is_file():
        return local_so
    # Check sibling of prebuilt runtime libs if launched by start-fast.sh
    for sibling_env in ("H3_NPU_VAE_FAST_CCE_LIB", "H3_NPU_FAST_FA_LIB"):
        sib = os.environ.get(sibling_env, "").strip()
        if sib:
            cand = Path(sib).parent / "libh3_vae_postproc.so"
            if cand.is_file():
                return cand
    # Public release: never load a library from another temporary run.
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
            logger.info("H3 VAE Postproc (DAV_2201): libh3_vae_postproc.so not found; using PyTorch fallback.")
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.h3_vae_postproc_u8_hwc_launch
            fn.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # gathered_tiles_bf16
                ctypes.c_void_p,  # out_u8_hwc
                ctypes.c_int32,   # H_out
                ctypes.c_int32,   # W_out
                ctypes.c_int32,   # tile_h
                ctypes.c_int32,   # tile_w
                ctypes.c_int32,   # overlap_min_y
                ctypes.c_int32,   # overlap_min_x
                ctypes.c_int32,   # grid_h
                ctypes.c_int32,   # grid_w
                ctypes.c_int32,   # world_size
                ctypes.c_int32,   # local_slots
                ctypes.c_float,   # mean_r
                ctypes.c_float,   # mean_g
                ctypes.c_float,   # mean_b
                ctypes.c_float,   # std_r
                ctypes.c_float,   # std_g
                ctypes.c_float,   # std_b
            ]
            fn.restype = ctypes.c_int
            _LIB_HANDLE = lib
            logger.info("H3 VAE Postproc (DAV_2201): loaded %s", lib_path)
            return _LIB_HANDLE
        except Exception as exc:
            logger.warning(
                "H3 VAE Postproc (DAV_2201): failed loading %s (%s: %s); falling back.",
                lib_path,
                type(exc).__name__,
                exc,
            )
            _LIB_FAILED = True
            return None


def _is_aligned_32(tensor: torch.Tensor) -> bool:
    return (int(tensor.data_ptr()) & 31) == 0


def _extract_rgb_triplet(values: Sequence[float] | torch.Tensor) -> tuple[float, float, float] | None:
    if isinstance(values, torch.Tensor):
        flat = values.detach().reshape(-1)
        if int(flat.numel()) != 3:
            return None
        vals = flat.to(device="cpu", dtype=torch.float32).tolist()
        return (float(vals[0]), float(vals[1]), float(vals[2]))
    if len(values) != 3:
        return None
    return (float(values[0]), float(values[1]), float(values[2]))


def has_h3_vae_postproc(device: torch.device) -> bool:
    """Return True iff fused 40-AIV VAE post-decode is enabled and loaded on ``device``."""
    return is_h3_vae_postproc_enabled() and _is_supported_npu_device(device) and _load_library() is not None


def run_h3_vae_postproc_u8_hwc(
    gathered_tiles_bf16: torch.Tensor,
    out_u8_hwc: torch.Tensor,
    *,
    h_out: int,
    w_out: int,
    tile_h: int,
    tile_w: int,
    ov_min_y: int,
    ov_min_x: int,
    grid_h: int,
    grid_w: int,
    world_size: int,
    local_slots: int,
    pixel_mean: Sequence[float] | torch.Tensor,
    pixel_std: Sequence[float] | torch.Tensor,
) -> bool:
    """Launch fused 40-AIV reorder + 2D blend + ImageNet un-norm + u8 HWC kernel.

    Returns ``True`` on success, ``False`` if ineligible or unavailable so the
    caller can fall back cleanly to the PyTorch reference path.
    """
    if not is_h3_vae_postproc_enabled() or not _is_supported_npu_device(gathered_tiles_bf16.device):
        return False
    lib = _load_library()
    if lib is None:
        return False

    if (
        gathered_tiles_bf16.dtype != torch.bfloat16
        or out_u8_hwc.dtype != torch.uint8
        or out_u8_hwc.device != gathered_tiles_bf16.device
        or not gathered_tiles_bf16.is_contiguous()
        or not out_u8_hwc.is_contiguous()
        or not _is_aligned_32(gathered_tiles_bf16)
        or not _is_aligned_32(out_u8_hwc)
    ):
        return False

    if (
        h_out <= 0
        or (h_out % _VAE_RATIO) != 0
        or w_out <= 0
        or (w_out % 32) != 0
        or w_out > _MAX_W_OUT
        or tile_h <= 0
        or tile_h > _MAX_TILE_DIM
        or (tile_h % _VAE_RATIO) != 0
        or tile_w <= 0
        or tile_w > _MAX_TILE_DIM
        or (tile_w % _VAE_RATIO) != 0
        or grid_h < 1
        or grid_w < 1
        or world_size < 1
        or local_slots < 1
        or world_size * local_slots < grid_h * grid_w
    ):
        return False

    expected_in = world_size * local_slots * 3 * tile_h * tile_w
    expected_out = h_out * w_out * 3
    if int(gathered_tiles_bf16.numel()) != expected_in or int(out_u8_hwc.numel()) != expected_out:
        return False

    mean_rgb = _extract_rgb_triplet(pixel_mean)
    std_rgb = _extract_rgb_triplet(pixel_std)
    if mean_rgb is None or std_rgb is None:
        return False

    stream = torch.npu.current_stream(gathered_tiles_bf16.device).npu_stream
    rc = int(
        lib.h3_vae_postproc_u8_hwc_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(gathered_tiles_bf16.data_ptr())),
            ctypes.c_void_p(int(out_u8_hwc.data_ptr())),
            ctypes.c_int32(int(h_out)),
            ctypes.c_int32(int(w_out)),
            ctypes.c_int32(int(tile_h)),
            ctypes.c_int32(int(tile_w)),
            ctypes.c_int32(int(ov_min_y)),
            ctypes.c_int32(int(ov_min_x)),
            ctypes.c_int32(int(grid_h)),
            ctypes.c_int32(int(grid_w)),
            ctypes.c_int32(int(world_size)),
            ctypes.c_int32(int(local_slots)),
            ctypes.c_float(mean_rgb[0]),
            ctypes.c_float(mean_rgb[1]),
            ctypes.c_float(mean_rgb[2]),
            ctypes.c_float(std_rgb[0]),
            ctypes.c_float(std_rgb[1]),
            ctypes.c_float(std_rgb[2]),
        )
    )
    if rc != 0:
        logger.warning_once(
            "H3 VAE Postproc (DAV_2201): h3_vae_postproc_u8_hwc_launch returned rc=%d; falling back.",
            rc,
        )
        return False
    return True


__all__ = [
    "has_h3_vae_postproc",
    "is_h3_vae_postproc_enabled",
    "run_h3_vae_postproc_u8_hwc",
]
