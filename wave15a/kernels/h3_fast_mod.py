# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) pure 40-AIV indexed modulation wrappers.

Loads a pre-built ``libh3_fast_mod.so`` (compiled offline from ``h3_fast_mod.cpp``
via ``bisheng -x asc --npu-arch=dav-2201``) exporting up to five fused 40-AIV kernels:
  1. ``run_h3_fast_gate_rms_norm_scale_shift``
  2. ``run_h3_fast_rms_norm_scale_shift``
  3. ``run_h3_fast_indexed_gate``
  4. ``run_h3_fast_add2_gate_rms_norm_scale_shift`` (optional Breakthrough A3 TP=2 fused reduce)
  5. ``run_h3_fast_add2_indexed_gate`` (optional Breakthrough A3 TP=2 fused reduce)

Falls back cleanly to Ascend-Triton ``indexed_modulation.py`` whenever the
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
_ADD2_GATE_RMS_FN: Any = None
_ADD2_GATE_FN: Any = None
_MAX_D = 5376


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_FAST_MOD_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_fast_mod.so"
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
    global _LIB_HANDLE, _LIB_FAILED, _ADD2_GATE_RMS_FN, _ADD2_GATE_FN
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
            logger.info("H3 Fast Mod (DAV_2201): libh3_fast_mod.so not found; using Triton fallback.")
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.h3_fast_gate_rms_norm_scale_shift_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # residual
                ctypes.c_void_p,  # branch
                ctypes.c_void_p,  # weight
                ctypes.c_void_p,  # gate
                ctypes.c_void_p,  # shift
                ctypes.c_void_p,  # scale
                ctypes.c_void_p,  # indices
                ctypes.c_void_p,  # residual_out
                ctypes.c_void_p,  # modulated_out
                ctypes.c_int32,   # M
                ctypes.c_int32,   # D
                ctypes.c_int32,   # idx_bytes
                ctypes.c_float,   # eps
            ]
            lib.h3_fast_gate_rms_norm_scale_shift_launch.restype = ctypes.c_int

            lib.h3_fast_rms_norm_scale_shift_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # weight
                ctypes.c_void_p,  # shift
                ctypes.c_void_p,  # scale
                ctypes.c_void_p,  # indices
                ctypes.c_void_p,  # modulated_out
                ctypes.c_int32,   # M
                ctypes.c_int32,   # D
                ctypes.c_int32,   # idx_bytes
                ctypes.c_float,   # eps
            ]
            lib.h3_fast_rms_norm_scale_shift_launch.restype = ctypes.c_int

            lib.h3_fast_indexed_gate_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # gate
                ctypes.c_void_p,  # other
                ctypes.c_void_p,  # indices
                ctypes.c_void_p,  # out
                ctypes.c_int32,   # M
                ctypes.c_int32,   # D
                ctypes.c_int32,   # idx_bytes
            ]
            lib.h3_fast_indexed_gate_launch.restype = ctypes.c_int

            add2_gate_rms = getattr(lib, "h3_fast_add2_gate_rms_norm_scale_shift_launch", None)
            if add2_gate_rms is not None:
                add2_gate_rms.argtypes = [
                    ctypes.c_void_p,  # stream
                    ctypes.c_void_p,  # residual
                    ctypes.c_void_p,  # branch_a
                    ctypes.c_void_p,  # branch_b
                    ctypes.c_void_p,  # weight
                    ctypes.c_void_p,  # gate
                    ctypes.c_void_p,  # shift
                    ctypes.c_void_p,  # scale
                    ctypes.c_void_p,  # indices
                    ctypes.c_void_p,  # residual_out
                    ctypes.c_void_p,  # modulated_out
                    ctypes.c_int32,   # M
                    ctypes.c_int32,   # D
                    ctypes.c_int32,   # idx_bytes
                    ctypes.c_float,   # eps
                ]
                add2_gate_rms.restype = ctypes.c_int
                _ADD2_GATE_RMS_FN = add2_gate_rms

            add2_gate = getattr(lib, "h3_fast_add2_indexed_gate_launch", None)
            if add2_gate is not None:
                add2_gate.argtypes = [
                    ctypes.c_void_p,  # stream
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # gate
                    ctypes.c_void_p,  # other_a
                    ctypes.c_void_p,  # other_b
                    ctypes.c_void_p,  # indices
                    ctypes.c_void_p,  # out
                    ctypes.c_int32,   # M
                    ctypes.c_int32,   # D
                    ctypes.c_int32,   # idx_bytes
                ]
                add2_gate.restype = ctypes.c_int
                _ADD2_GATE_FN = add2_gate

            _LIB_HANDLE = lib
            logger.info(
                "H3 Fast Mod (DAV_2201): loaded %s (add2=%s)",
                lib_path,
                bool(_ADD2_GATE_RMS_FN is not None and _ADD2_GATE_FN is not None),
            )
            return _LIB_HANDLE
        except Exception as exc:
            logger.warning(
                "H3 Fast Mod (DAV_2201): failed loading %s (%s: %s); falling back.",
                lib_path,
                type(exc).__name__,
                exc,
            )
            _LIB_FAILED = True
            return None


def _idx_bytes(indices: torch.Tensor) -> int:
    if indices.dtype == torch.int32:
        return 4
    if indices.dtype == torch.int64:
        return 8
    return 0


def run_h3_fast_gate_rms_norm_scale_shift(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    residual_out: torch.Tensor,
    modulated_out: torch.Tensor,
    *,
    eps: float,
) -> bool:
    """Launch DAV_2201 40-AIV fused gate + residual + RMSNorm + AdaLN."""
    dev = residual.device
    if not _is_supported_npu_device(dev):
        return False
    lib = _load_library()
    if lib is None:
        return False

    idx_b = _idx_bytes(indices)
    if (
        idx_b == 0
        or residual.ndim != 2
        or branch.shape != residual.shape
        or residual_out.shape != residual.shape
        or modulated_out.shape != residual.shape
        or indices.ndim != 1
        or int(indices.shape[0]) != int(residual.shape[0])
    ):
        return False

    m, d = int(residual.shape[0]), int(residual.shape[1])
    if (
        m < 0
        or d <= 0
        or d > _MAX_D
        or (d % 64) != 0
        or weight.shape != (d,)
        or gate.ndim != 2
        or shift.ndim != 2
        or scale.ndim != 2
        or int(gate.shape[1]) != d
        or int(shift.shape[1]) != d
        or int(scale.shape[1]) != d
        or residual.dtype != torch.bfloat16
        or branch.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or shift.dtype != torch.bfloat16
        or scale.dtype != torch.bfloat16
        or residual_out.dtype != torch.bfloat16
        or modulated_out.dtype != torch.bfloat16
        or not (
            residual.is_contiguous()
            and branch.is_contiguous()
            and weight.is_contiguous()
            and gate.is_contiguous()
            and shift.is_contiguous()
            and scale.is_contiguous()
            and indices.is_contiguous()
            and residual_out.is_contiguous()
            and modulated_out.is_contiguous()
        )
        or branch.device != dev
        or weight.device != dev
        or gate.device != dev
        or shift.device != dev
        or scale.device != dev
        or indices.device != dev
        or residual_out.device != dev
        or modulated_out.device != dev
    ):
        return False

    if m == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_fast_gate_rms_norm_scale_shift_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(residual.data_ptr())),
            ctypes.c_void_p(int(branch.data_ptr())),
            ctypes.c_void_p(int(weight.data_ptr())),
            ctypes.c_void_p(int(gate.data_ptr())),
            ctypes.c_void_p(int(shift.data_ptr())),
            ctypes.c_void_p(int(scale.data_ptr())),
            ctypes.c_void_p(int(indices.data_ptr())),
            ctypes.c_void_p(int(residual_out.data_ptr())),
            ctypes.c_void_p(int(modulated_out.data_ptr())),
            ctypes.c_int32(m),
            ctypes.c_int32(d),
            ctypes.c_int32(idx_b),
            ctypes.c_float(float(eps)),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fast Mod (DAV_2201): gate_rms_norm_scale_shift rc=%d; falling back.", rc)
        return False
    return True


def run_h3_fast_rms_norm_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    modulated_out: torch.Tensor,
    *,
    eps: float,
) -> bool:
    """Launch DAV_2201 40-AIV fused RMSNorm + indexed scale/shift."""
    dev = x.device
    if not _is_supported_npu_device(dev):
        return False
    lib = _load_library()
    if lib is None:
        return False

    idx_b = _idx_bytes(indices)
    if (
        idx_b == 0
        or x.ndim != 2
        or modulated_out.shape != x.shape
        or indices.ndim != 1
        or int(indices.shape[0]) != int(x.shape[0])
    ):
        return False

    m, d = int(x.shape[0]), int(x.shape[1])
    if (
        m < 0
        or d <= 0
        or d > _MAX_D
        or (d % 64) != 0
        or weight.shape != (d,)
        or shift.ndim != 2
        or scale.ndim != 2
        or int(shift.shape[1]) != d
        or int(scale.shape[1]) != d
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or shift.dtype != torch.bfloat16
        or scale.dtype != torch.bfloat16
        or modulated_out.dtype != torch.bfloat16
        or not (
            x.is_contiguous()
            and weight.is_contiguous()
            and shift.is_contiguous()
            and scale.is_contiguous()
            and indices.is_contiguous()
            and modulated_out.is_contiguous()
        )
        or weight.device != dev
        or shift.device != dev
        or scale.device != dev
        or indices.device != dev
        or modulated_out.device != dev
    ):
        return False

    if m == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_fast_rms_norm_scale_shift_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x.data_ptr())),
            ctypes.c_void_p(int(weight.data_ptr())),
            ctypes.c_void_p(int(shift.data_ptr())),
            ctypes.c_void_p(int(scale.data_ptr())),
            ctypes.c_void_p(int(indices.data_ptr())),
            ctypes.c_void_p(int(modulated_out.data_ptr())),
            ctypes.c_int32(m),
            ctypes.c_int32(d),
            ctypes.c_int32(idx_b),
            ctypes.c_float(float(eps)),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fast Mod (DAV_2201): rms_norm_scale_shift rc=%d; falling back.", rc)
        return False
    return True


def run_h3_fast_indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Launch DAV_2201 40-AIV fused indexed gated residual."""
    dev = x.device
    if not _is_supported_npu_device(dev):
        return False
    lib = _load_library()
    if lib is None:
        return False

    idx_b = _idx_bytes(indices)
    if (
        idx_b == 0
        or x.ndim != 2
        or other.shape != x.shape
        or out.shape != x.shape
        or indices.ndim != 1
        or int(indices.shape[0]) != int(x.shape[0])
    ):
        return False

    m, d = int(x.shape[0]), int(x.shape[1])
    if (
        m < 0
        or d <= 0
        or d > _MAX_D
        or (d % 64) != 0
        or gate.ndim != 2
        or int(gate.shape[1]) != d
        or x.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or other.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or not (
            x.is_contiguous()
            and gate.is_contiguous()
            and other.is_contiguous()
            and indices.is_contiguous()
            and out.is_contiguous()
        )
        or gate.device != dev
        or other.device != dev
        or indices.device != dev
        or out.device != dev
    ):
        return False

    if m == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_fast_indexed_gate_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x.data_ptr())),
            ctypes.c_void_p(int(gate.data_ptr())),
            ctypes.c_void_p(int(other.data_ptr())),
            ctypes.c_void_p(int(indices.data_ptr())),
            ctypes.c_void_p(int(out.data_ptr())),
            ctypes.c_int32(m),
            ctypes.c_int32(d),
            ctypes.c_int32(idx_b),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fast Mod (DAV_2201): indexed_gate rc=%d; falling back.", rc)
        return False
    return True


def is_h3_fast_mod_add2_available(device: torch.device) -> bool:
    """Return True iff both Add2 TP=2 fused modulation launchers are loaded for ``device``."""
    return (
        _is_supported_npu_device(device)
        and _load_library() is not None
        and _ADD2_GATE_RMS_FN is not None
        and _ADD2_GATE_FN is not None
    )


def run_h3_fast_add2_gate_rms_norm_scale_shift(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch_a: torch.Tensor,
    branch_b: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    residual_out: torch.Tensor,
    modulated_out: torch.Tensor,
    *,
    eps: float,
) -> bool:
    """Launch DAV_2201 40-AIV fused TP=2 (branch_a + branch_b) + gate + residual + RMSNorm + AdaLN."""
    dev = residual.device
    if not _is_supported_npu_device(dev):
        return False
    if _load_library() is None or _ADD2_GATE_RMS_FN is None:
        return False

    idx_b = _idx_bytes(indices)
    if (
        idx_b == 0
        or residual.ndim != 2
        or branch_a.shape != residual.shape
        or branch_b.shape != residual.shape
        or residual_out.shape != residual.shape
        or modulated_out.shape != residual.shape
        or indices.ndim != 1
        or int(indices.shape[0]) != int(residual.shape[0])
    ):
        return False

    m, d = int(residual.shape[0]), int(residual.shape[1])
    if (
        m < 0
        or d <= 0
        or d > _MAX_D
        or (d % 64) != 0
        or weight.shape != (d,)
        or gate.ndim != 2
        or shift.ndim != 2
        or scale.ndim != 2
        or int(gate.shape[1]) != d
        or int(shift.shape[1]) != d
        or int(scale.shape[1]) != d
        or residual.dtype != torch.bfloat16
        or branch_a.dtype != torch.bfloat16
        or branch_b.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or shift.dtype != torch.bfloat16
        or scale.dtype != torch.bfloat16
        or residual_out.dtype != torch.bfloat16
        or modulated_out.dtype != torch.bfloat16
        or not (
            residual.is_contiguous()
            and branch_a.is_contiguous()
            and branch_b.is_contiguous()
            and weight.is_contiguous()
            and gate.is_contiguous()
            and shift.is_contiguous()
            and scale.is_contiguous()
            and indices.is_contiguous()
            and residual_out.is_contiguous()
            and modulated_out.is_contiguous()
        )
        or branch_a.device != dev
        or branch_b.device != dev
        or weight.device != dev
        or gate.device != dev
        or shift.device != dev
        or scale.device != dev
        or indices.device != dev
        or residual_out.device != dev
        or modulated_out.device != dev
    ):
        return False

    if m == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        _ADD2_GATE_RMS_FN(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(residual.data_ptr())),
            ctypes.c_void_p(int(branch_a.data_ptr())),
            ctypes.c_void_p(int(branch_b.data_ptr())),
            ctypes.c_void_p(int(weight.data_ptr())),
            ctypes.c_void_p(int(gate.data_ptr())),
            ctypes.c_void_p(int(shift.data_ptr())),
            ctypes.c_void_p(int(scale.data_ptr())),
            ctypes.c_void_p(int(indices.data_ptr())),
            ctypes.c_void_p(int(residual_out.data_ptr())),
            ctypes.c_void_p(int(modulated_out.data_ptr())),
            ctypes.c_int32(m),
            ctypes.c_int32(d),
            ctypes.c_int32(idx_b),
            ctypes.c_float(float(eps)),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fast Mod (DAV_2201): add2_gate_rms_norm_scale_shift rc=%d; falling back.", rc)
        return False
    return True


def run_h3_fast_add2_indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other_a: torch.Tensor,
    other_b: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Launch DAV_2201 40-AIV fused TP=2 (other_a + other_b) + indexed gated residual."""
    dev = x.device
    if not _is_supported_npu_device(dev):
        return False
    if _load_library() is None or _ADD2_GATE_FN is None:
        return False

    idx_b = _idx_bytes(indices)
    if (
        idx_b == 0
        or x.ndim != 2
        or other_a.shape != x.shape
        or other_b.shape != x.shape
        or out.shape != x.shape
        or indices.ndim != 1
        or int(indices.shape[0]) != int(x.shape[0])
    ):
        return False

    m, d = int(x.shape[0]), int(x.shape[1])
    if (
        m < 0
        or d <= 0
        or d > _MAX_D
        or (d % 64) != 0
        or gate.ndim != 2
        or int(gate.shape[1]) != d
        or x.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or other_a.dtype != torch.bfloat16
        or other_b.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or not (
            x.is_contiguous()
            and gate.is_contiguous()
            and other_a.is_contiguous()
            and other_b.is_contiguous()
            and indices.is_contiguous()
            and out.is_contiguous()
        )
        or gate.device != dev
        or other_a.device != dev
        or other_b.device != dev
        or indices.device != dev
        or out.device != dev
    ):
        return False

    if m == 0:
        return True

    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        _ADD2_GATE_FN(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x.data_ptr())),
            ctypes.c_void_p(int(gate.data_ptr())),
            ctypes.c_void_p(int(other_a.data_ptr())),
            ctypes.c_void_p(int(other_b.data_ptr())),
            ctypes.c_void_p(int(indices.data_ptr())),
            ctypes.c_void_p(int(out.data_ptr())),
            ctypes.c_int32(m),
            ctypes.c_int32(d),
            ctypes.c_int32(idx_b),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fast Mod (DAV_2201): add2_indexed_gate rc=%d; falling back.", rc)
        return False
    return True
