# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline-compiled Ascend A3 (DAV_2201) MIX_AIC_1_2 fused QKV GEMM + QK-Norm + RoPE + BNSD wrapper.

Loads a pre-built ``libh3_fused_qkv_rope_bnsd.so`` (compiled offline from
``h3_fused_qkv_rope_bnsd.cpp`` via ``bisheng -x asc --npu-arch=dav-2201``) and
computes exact ``QKV_GEMM(FRACTAL_NZ) -> QK-RMSNorm + Partial-96 NeoX RoPE +
zero-cycle q_scale fold + FP16 V + contiguous BNSD scatter + [s_q, s_pad)
tail zeroing`` in one Cube+Vector kernel via a 2.5 MiB L2-resident ping-pong
ring buffer (zero weight reordering on ``[K, 3*H*128]`` ``FRACTAL_NZ``).

Wave 13 v2 extensions (100% backward compatible with Wave 12):
  - ``run_h3_fused_qkv_rope_bnsd_region``: N-slice zero-double-read two-phase SP overlap (B = 1).
  - ``run_h3_fused_qkv_rope_bnsd_batched``: Batched DiT ``B in 1..8`` writing directly to
    ``[B, H, s_pad, 128]`` BNSD outputs with per-item ``kv_seqlens`` masking.

Falls back cleanly whenever the library, target architecture, or tensor
invariants are not met.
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
_WORKSPACE_BYTES: int = 0
_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}


def _resolve_lib_path() -> Path | None:
    env_lib = os.environ.get("H3_NPU_FUSED_QKV_BNSD_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    local_so = Path(__file__).resolve().parent / "libh3_fused_qkv_rope_bnsd.so"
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
                "H3 Fused QKV+RoPE+BNSD (DAV_2201): libh3_fused_qkv_rope_bnsd.so not found; falling back."
            )
            _LIB_FAILED = True
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.h3_fused_qkv_rope_bnsd_workspace_bytes.argtypes = []
            lib.h3_fused_qkv_rope_bnsd_workspace_bytes.restype = ctypes.c_int64
            lib.h3_fused_qkv_rope_bnsd_launch.argtypes = [
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # x_bf16
                ctypes.c_void_p,  # w_qkv_nz
                ctypes.c_void_p,  # q_norm_w
                ctypes.c_void_p,  # k_norm_w
                ctypes.c_void_p,  # rope_table
                ctypes.c_void_p,  # q_out_bnsd
                ctypes.c_void_p,  # k_out_bnsd
                ctypes.c_void_p,  # v_out_bnsd
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,   # M
                ctypes.c_int32,   # K
                ctypes.c_int32,   # heads
                ctypes.c_int32,   # row_offset
                ctypes.c_int32,   # s_q
                ctypes.c_int32,   # kv_seqlen
                ctypes.c_int32,   # s_pad
                ctypes.c_float,   # eps
                ctypes.c_float,   # q_scale
                ctypes.c_int32,   # zero_tail_rows
            ]
            lib.h3_fused_qkv_rope_bnsd_launch.restype = ctypes.c_int

            region_fn = getattr(lib, "h3_fused_qkv_rope_bnsd_region_launch", None)
            if region_fn is not None:
                region_fn.argtypes = [
                    ctypes.c_void_p,  # stream
                    ctypes.c_void_p,  # x_bf16
                    ctypes.c_void_p,  # w_qkv_nz
                    ctypes.c_void_p,  # q_norm_w
                    ctypes.c_void_p,  # k_norm_w
                    ctypes.c_void_p,  # rope_table
                    ctypes.c_void_p,  # q_out_bnsd
                    ctypes.c_void_p,  # k_out_bnsd
                    ctypes.c_void_p,  # v_out_bnsd
                    ctypes.c_void_p,  # workspace
                    ctypes.c_int32,   # M_total
                    ctypes.c_int32,   # K
                    ctypes.c_int32,   # heads
                    ctypes.c_int32,   # s_q
                    ctypes.c_int32,   # kv_seqlen
                    ctypes.c_int32,   # s_pad
                    ctypes.c_float,   # eps
                    ctypes.c_float,   # q_scale
                    ctypes.c_int32,   # zero_tail_rows
                    ctypes.c_int32,   # phase
                    ctypes.c_int32,   # split_nb
                    ctypes.c_int32,   # my_rank
                ]
                region_fn.restype = ctypes.c_int

            batched_fn = getattr(lib, "h3_fused_qkv_rope_bnsd_batched_launch", None)
            if batched_fn is not None:
                batched_fn.argtypes = [
                    ctypes.c_void_p,  # stream
                    ctypes.c_void_p,  # x_bf16
                    ctypes.c_void_p,  # w_qkv_nz
                    ctypes.c_void_p,  # q_norm_w
                    ctypes.c_void_p,  # k_norm_w
                    ctypes.c_void_p,  # rope_packed
                    ctypes.c_void_p,  # q_out_bnsd
                    ctypes.c_void_p,  # k_out_bnsd
                    ctypes.c_void_p,  # v_out_bnsd
                    ctypes.c_void_p,  # workspace
                    ctypes.c_int32,   # M
                    ctypes.c_int32,   # K
                    ctypes.c_int32,   # heads
                    ctypes.c_int32,   # batch_size
                    ctypes.c_int32,   # item_rows
                    ctypes.c_int32,   # row_offset
                    ctypes.c_int32,   # s_pad
                    ctypes.c_int32,   # kv0
                    ctypes.c_int32,   # kv1
                    ctypes.c_int32,   # kv2
                    ctypes.c_int32,   # kv3
                    ctypes.c_int32,   # kv4
                    ctypes.c_int32,   # kv5
                    ctypes.c_int32,   # kv6
                    ctypes.c_int32,   # kv7
                    ctypes.c_float,   # eps
                    ctypes.c_float,   # q_scale
                    ctypes.c_int32,   # zero_tail_rows
                ]
                batched_fn.restype = ctypes.c_int

            ws_bytes = int(lib.h3_fused_qkv_rope_bnsd_workspace_bytes())
            if ws_bytes <= 0:
                raise RuntimeError(f"invalid workspace size {ws_bytes}")
            _LIB_HANDLE = lib
            _WORKSPACE_BYTES = ws_bytes
            logger.info(
                "H3 Fused QKV+RoPE+BNSD (DAV_2201): loaded %s (L2 ring workspace=%.2f MiB, region=%s, batched=%s)",
                lib_path,
                ws_bytes / (1024 * 1024),
                region_fn is not None,
                batched_fn is not None,
            )
            return _LIB_HANDLE, _WORKSPACE_BYTES
        except Exception as exc:
            logger.warning(
                "H3 Fused QKV+RoPE+BNSD (DAV_2201): failed loading %s (%s: %s); falling back.",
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


def is_h3_fused_qkv_rope_bnsd_available(device: torch.device) -> bool:
    """Return True iff ``libh3_fused_qkv_rope_bnsd.so`` is loaded and supported on ``device``."""
    return _is_supported_npu_device(device) and _load_library() is not None


def is_h3_fused_qkv_rope_bnsd_region_available(device: torch.device) -> bool:
    """Return True iff the Wave 13 N-slice two-phase overlap launcher is available."""
    if not _is_supported_npu_device(device):
        return False
    loaded = _load_library()
    return loaded is not None and getattr(loaded[0], "h3_fused_qkv_rope_bnsd_region_launch", None) is not None


def is_h3_fused_qkv_rope_bnsd_batched_available(device: torch.device) -> bool:
    """Return True iff the Wave 13 batched (B = 1..8) BNSD launcher is available."""
    if not _is_supported_npu_device(device):
        return False
    loaded = _load_library()
    return loaded is not None and getattr(loaded[0], "h3_fused_qkv_rope_bnsd_batched_launch", None) is not None


def run_h3_fused_qkv_rope_bnsd(
    x_bf16: torch.Tensor,
    w_qkv_nz: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_table: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    row_offset: int,
    s_q: int,
    kv_seqlen: int,
    eps: float,
    q_scale: float = 1.0,
    zero_tail_rows: int = 1,
) -> bool:
    """Launch DAV_2201 MIX_AIC_1_2 fused QKV GEMM + QK-Norm + RoPE + BNSD scatter.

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
        or w_qkv_nz.ndim != 2
        or q_norm_w.shape != (128,)
        or k_norm_w.shape != (128,)
        or rope_table.ndim != 2
        or int(rope_table.shape[1]) != 96
        or q_out.ndim != 4
        or k_out.ndim != 4
        or v_out.ndim != 4
        or int(q_out.shape[0]) != 1
        or int(q_out.shape[3]) != 128
        or k_out.shape != q_out.shape
        or v_out.shape != q_out.shape
        or x_bf16.dtype != torch.bfloat16
        or w_qkv_nz.dtype != torch.bfloat16
        or q_norm_w.dtype != torch.bfloat16
        or k_norm_w.dtype != torch.bfloat16
        or rope_table.dtype != torch.bfloat16
        or q_out.dtype != torch.bfloat16
        or k_out.dtype != torch.bfloat16
        or v_out.dtype != torch.float16
        or w_qkv_nz.device != dev
        or q_norm_w.device != dev
        or k_norm_w.device != dev
        or rope_table.device != dev
        or q_out.device != dev
        or k_out.device != dev
        or v_out.device != dev
        or not (
            x_bf16.is_contiguous()
            and w_qkv_nz.is_contiguous()
            and q_norm_w.is_contiguous()
            and k_norm_w.is_contiguous()
            and rope_table.is_contiguous()
            and q_out.is_contiguous()
            and k_out.is_contiguous()
            and v_out.is_contiguous()
        )
    ):
        return False

    m_dim, k_dim = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    heads = int(q_out.shape[1])
    s_pad = int(q_out.shape[2])
    row_off = int(row_offset)
    s_q_i = int(s_q)
    kv_len = int(kv_seqlen)
    if (
        m_dim <= 0
        or (m_dim % 64) != 0
        or k_dim <= 0
        or (k_dim % 128) != 0
        or k_dim > 65535
        or heads <= 0
        or (heads % 2) != 0
        or (3 * heads * 128) > 65535
        or tuple(w_qkv_nz.shape) != (k_dim, 3 * heads * 128)
        or row_off < 0
        or s_q_i <= 0
        or kv_len <= 0
        or kv_len > s_q_i
        or s_pad < s_q_i
        or (row_off + m_dim) > s_pad
        or int(rope_table.shape[0]) < min(s_q_i, row_off + m_dim)
    ):
        return False

    ws = _get_workspace(dev, ws_bytes)
    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        lib.h3_fused_qkv_rope_bnsd_launch(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x_bf16.data_ptr())),
            ctypes.c_void_p(int(w_qkv_nz.data_ptr())),
            ctypes.c_void_p(int(q_norm_w.data_ptr())),
            ctypes.c_void_p(int(k_norm_w.data_ptr())),
            ctypes.c_void_p(int(rope_table.data_ptr())),
            ctypes.c_void_p(int(q_out.data_ptr())),
            ctypes.c_void_p(int(k_out.data_ptr())),
            ctypes.c_void_p(int(v_out.data_ptr())),
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int32(m_dim),
            ctypes.c_int32(k_dim),
            ctypes.c_int32(heads),
            ctypes.c_int32(row_off),
            ctypes.c_int32(s_q_i),
            ctypes.c_int32(kv_len),
            ctypes.c_int32(s_pad),
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(q_scale)),
            ctypes.c_int32(1 if zero_tail_rows else 0),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fused QKV+RoPE+BNSD (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True


def run_h3_fused_qkv_rope_bnsd_region(
    x_bf16: torch.Tensor,
    w_qkv_nz: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_table: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    m_total: int,
    kv_seqlen: int,
    eps: float,
    q_scale: float = 1.0,
    zero_tail_rows: int = 1,
    phase: int,
    split_nb: int,
    my_rank: int,
    s_q: int | None = None,
) -> bool:
    """Launch DAV_2201 N-slice zero-double-read two-phase SP overlapped QKV+RoPE+BNSD (B = 1).

    - ``rope_table`` MUST cover global rows ``[0, s_q)`` in BOTH phases.
    - Pass ``zero_tail_rows=1`` in BOTH ``phase=1`` and ``phase=2`` so rank 0 and rank 1
      both zero ``[s_q, s_pad)`` exactly once per head.
    """
    dev = x_bf16.device
    if not _is_supported_npu_device(dev):
        return False
    loaded = _load_library()
    if loaded is None:
        return False
    lib, ws_bytes = loaded
    region_fn = getattr(lib, "h3_fused_qkv_rope_bnsd_region_launch", None)
    if region_fn is None:
        return False

    if (
        x_bf16.ndim != 2
        or w_qkv_nz.ndim != 2
        or q_norm_w.shape != (128,)
        or k_norm_w.shape != (128,)
        or rope_table.ndim != 2
        or int(rope_table.shape[1]) != 96
        or q_out.ndim != 4
        or k_out.ndim != 4
        or v_out.ndim != 4
        or int(q_out.shape[0]) != 1
        or int(q_out.shape[3]) != 128
        or k_out.shape != q_out.shape
        or v_out.shape != q_out.shape
        or x_bf16.dtype != torch.bfloat16
        or w_qkv_nz.dtype != torch.bfloat16
        or q_norm_w.dtype != torch.bfloat16
        or k_norm_w.dtype != torch.bfloat16
        or rope_table.dtype != torch.bfloat16
        or q_out.dtype != torch.bfloat16
        or k_out.dtype != torch.bfloat16
        or v_out.dtype != torch.float16
        or w_qkv_nz.device != dev
        or q_norm_w.device != dev
        or k_norm_w.device != dev
        or rope_table.device != dev
        or q_out.device != dev
        or k_out.device != dev
        or v_out.device != dev
        or not (
            x_bf16.is_contiguous()
            and w_qkv_nz.is_contiguous()
            and q_norm_w.is_contiguous()
            and k_norm_w.is_contiguous()
            and rope_table.is_contiguous()
            and q_out.is_contiguous()
            and k_out.is_contiguous()
            and v_out.is_contiguous()
        )
    ):
        return False

    m_tot = int(m_total)
    s_q_i = m_tot if s_q is None else int(s_q)
    kv_len = int(kv_seqlen)
    ph = int(phase)
    s_nb = int(split_nb)
    rk = int(my_rank)
    x_rows, k_dim = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    heads = int(q_out.shape[1])
    s_pad = int(q_out.shape[2])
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
        or heads <= 0
        or (heads % 2) != 0
        or (3 * heads * 128) > 65535
        or s_nb < 0
        or s_nb > (3 * (heads // 2))
        or tuple(w_qkv_nz.shape) != (k_dim, 3 * heads * 128)
        or s_q_i <= 0
        or kv_len <= 0
        or kv_len > s_q_i
        or s_pad < s_q_i
        or m_tot > s_pad
        or int(rope_table.shape[0]) < min(s_q_i, m_tot)
    ):
        return False

    ws = _get_workspace(dev, ws_bytes)
    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        region_fn(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x_bf16.data_ptr())),
            ctypes.c_void_p(int(w_qkv_nz.data_ptr())),
            ctypes.c_void_p(int(q_norm_w.data_ptr())),
            ctypes.c_void_p(int(k_norm_w.data_ptr())),
            ctypes.c_void_p(int(rope_table.data_ptr())),
            ctypes.c_void_p(int(q_out.data_ptr())),
            ctypes.c_void_p(int(k_out.data_ptr())),
            ctypes.c_void_p(int(v_out.data_ptr())),
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int32(m_tot),
            ctypes.c_int32(k_dim),
            ctypes.c_int32(heads),
            ctypes.c_int32(s_q_i),
            ctypes.c_int32(kv_len),
            ctypes.c_int32(s_pad),
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(q_scale)),
            ctypes.c_int32(1 if zero_tail_rows else 0),
            ctypes.c_int32(ph),
            ctypes.c_int32(s_nb),
            ctypes.c_int32(rk),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fused QKV+RoPE+BNSD Region (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True


def run_h3_fused_qkv_rope_bnsd_batched(
    x_bf16: torch.Tensor,
    w_qkv_nz: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_packed: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    item_rows: int,
    row_offset: int,
    kv_seqlens: Sequence[int],
    eps: float,
    q_scale: float = 1.0,
    zero_tail_rows: int = 1,
) -> bool:
    """Launch DAV_2201 MIX_AIC_1_2 batched fused QKV+RoPE+BNSD for ``B in 1..8`` items.

    Writes directly to ``[B, H, s_pad, 128]`` BNSD buffers with per-item ``kv_seqlens`` masking.
    In two-half SP mode, pass ``zero_tail_rows=1`` on BOTH shard halves so every item's
    ``[item_rows, s_pad)`` tail is zeroed exactly once.
    """
    dev = x_bf16.device
    if not _is_supported_npu_device(dev):
        return False
    loaded = _load_library()
    if loaded is None:
        return False
    lib, ws_bytes = loaded
    batched_fn = getattr(lib, "h3_fused_qkv_rope_bnsd_batched_launch", None)
    if batched_fn is None:
        return False

    b_sz = len(kv_seqlens)
    if b_sz < 1 or b_sz > 8:
        return False

    if (
        x_bf16.ndim != 2
        or w_qkv_nz.ndim != 2
        or q_norm_w.shape != (128,)
        or k_norm_w.shape != (128,)
        or rope_packed.ndim != 2
        or int(rope_packed.shape[1]) != 96
        or q_out.ndim != 4
        or k_out.ndim != 4
        or v_out.ndim != 4
        or int(q_out.shape[0]) != b_sz
        or int(q_out.shape[3]) != 128
        or k_out.shape != q_out.shape
        or v_out.shape != q_out.shape
        or x_bf16.dtype != torch.bfloat16
        or w_qkv_nz.dtype != torch.bfloat16
        or q_norm_w.dtype != torch.bfloat16
        or k_norm_w.dtype != torch.bfloat16
        or rope_packed.dtype != torch.bfloat16
        or q_out.dtype != torch.bfloat16
        or k_out.dtype != torch.bfloat16
        or v_out.dtype != torch.float16
        or w_qkv_nz.device != dev
        or q_norm_w.device != dev
        or k_norm_w.device != dev
        or rope_packed.device != dev
        or q_out.device != dev
        or k_out.device != dev
        or v_out.device != dev
        or not (
            x_bf16.is_contiguous()
            and w_qkv_nz.is_contiguous()
            and q_norm_w.is_contiguous()
            and k_norm_w.is_contiguous()
            and rope_packed.is_contiguous()
            and q_out.is_contiguous()
            and k_out.is_contiguous()
            and v_out.is_contiguous()
        )
    ):
        return False

    m_dim, k_dim = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    heads = int(q_out.shape[1])
    s_pad = int(q_out.shape[2])
    item_r = int(item_rows)
    row_off = int(row_offset)
    kv_list = [int(kv) for kv in kv_seqlens]
    if (
        m_dim <= 0
        or (m_dim % 64) != 0
        or k_dim <= 0
        or (k_dim % 128) != 0
        or k_dim > 65535
        or heads <= 0
        or (heads % 2) != 0
        or (3 * heads * 128) > 65535
        or tuple(w_qkv_nz.shape) != (k_dim, 3 * heads * 128)
        or item_r <= 0
        or (item_r % 64) != 0
        or row_off < 0
        or (row_off % 64) != 0
        or s_pad < item_r
        or (row_off + m_dim) > (b_sz * item_r)
        or int(rope_packed.shape[0]) < (b_sz * item_r)
        or any(kv <= 0 or kv > item_r for kv in kv_list)
    ):
        return False

    kv_pad = kv_list + [1] * (8 - b_sz)
    ws = _get_workspace(dev, ws_bytes)
    stream = torch.npu.current_stream(dev).npu_stream
    rc = int(
        batched_fn(
            ctypes.c_void_p(int(stream)),
            ctypes.c_void_p(int(x_bf16.data_ptr())),
            ctypes.c_void_p(int(w_qkv_nz.data_ptr())),
            ctypes.c_void_p(int(q_norm_w.data_ptr())),
            ctypes.c_void_p(int(k_norm_w.data_ptr())),
            ctypes.c_void_p(int(rope_packed.data_ptr())),
            ctypes.c_void_p(int(q_out.data_ptr())),
            ctypes.c_void_p(int(k_out.data_ptr())),
            ctypes.c_void_p(int(v_out.data_ptr())),
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int32(m_dim),
            ctypes.c_int32(k_dim),
            ctypes.c_int32(heads),
            ctypes.c_int32(b_sz),
            ctypes.c_int32(item_r),
            ctypes.c_int32(row_off),
            ctypes.c_int32(s_pad),
            ctypes.c_int32(kv_pad[0]),
            ctypes.c_int32(kv_pad[1]),
            ctypes.c_int32(kv_pad[2]),
            ctypes.c_int32(kv_pad[3]),
            ctypes.c_int32(kv_pad[4]),
            ctypes.c_int32(kv_pad[5]),
            ctypes.c_int32(kv_pad[6]),
            ctypes.c_int32(kv_pad[7]),
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(q_scale)),
            ctypes.c_int32(1 if zero_tail_rows else 0),
        )
    )
    if rc != 0:
        logger.warning_once("H3 Fused QKV+RoPE+BNSD Batched (DAV_2201): launch returned rc=%d; falling back.", rc)
        return False
    return True
