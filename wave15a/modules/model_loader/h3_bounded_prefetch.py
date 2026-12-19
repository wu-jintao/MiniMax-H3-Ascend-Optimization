# SPDX-License-Identifier: Apache-2.0
"""Opt-in H3 bounded safetensors weight loaders.

Provides two NPU-gated modes:
1. B8 baseline mode (`H3_NPU_SERIAL_TENSOR_PREFETCH=1`, `H3_NPU_FAST_WEIGHT_LOAD!=1`):
   Exact current-tensor read-ahead hint (`CurrentTensorReader`), yielding tensors
   from `safetensors.safe_open`.
2. Wave 0 fast mode (`H3_NPU_FAST_WEIGHT_LOAD=1`):
   - Upfront shard pruning via sibling `*.safetensors.index.json` or header inspection
     (skipping shards with 0 wanted keys, e.g. text_encoder shards 12-13, and filtering
     vision tower keys when `H3_NPU_SKIP_VISION_TOWER=1` and safe).
   - Bounded async ring-buffer prefetcher (`H3_NPU_PREFETCH_RING_MB`, default 256 MiB;
     `H3_NPU_PREFETCH_WORKERS`, default 4; `H3_NPU_LARGE_TENSOR_TRIM_MB`, default 768 MiB)
     using `os.preadv` directly into reusable `bytearray` buffers wrapped as zero-copy
     `torch.frombuffer(...).view(dtype).reshape(shape)`.
   - Refcount-verified buffer reuse so retained tensors are never overwritten.
   - Cgroup page-cache hygiene via `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`.
   - Optional rank-staggered shard ordering (`H3_NPU_STAGGER_SHARDS=1`) when TP > 1.
   - Wave 4A Rank-0 Single-Read NAS + HCCS Broadcast (`H3_NPU_RANK0_BCAST_LOAD=1`,
     default on): Rank 0 reads NAS once and broadcasts each tensor over HCCS/NCCL
     after deterministic manifest consensus (`all_gather_object`), while non-zero
     ranks open zero shard FDs during streaming and keep a bounded refcount-safe
     CPU receive buffer.
"""
from __future__ import annotations

import collections
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import dataclasses
import gc
import hashlib
import json
import logging
import os
import re
import struct
import sys
import threading
from typing import Any

MAX_TENSOR_BYTES = 512 * 1024**2
READ_BLOCK_BYTES = 8 * 1024**2
MAX_HEADER_BYTES = 8 * 1024**2

DEFAULT_PREFETCH_RING_MB = 256
DEFAULT_PREFETCH_WORKERS = 4
DEFAULT_LARGE_TENSOR_TRIM_MB = 768
_PREADV_CHUNK_BYTES = 16 * 1024**2
_PARALLEL_TENSOR_MIN_BYTES = 16 * 1024**2
_FADVISE_STRIDE_BYTES = 64 * 1024**2
_LARGE_TENSOR_TRIM_BYTES = DEFAULT_LARGE_TENSOR_TRIM_MB * 1024**2
_VISION_KEY_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision.",
    "model.vision.",
)
_INDEX_FILENAMES = (
    "model.safetensors.index.json",
    "diffusion_pytorch_model.safetensors.index.json",
)


def _get_logger():
    try:
        from vllm.logger import init_logger

        return init_logger(__name__)
    except ImportError:
        return logging.getLogger(__name__)


def _natural_sort_key(filepath: str) -> list[Any]:
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", os.path.basename(filepath))]


def _sole_bytearray_refcount() -> int:
    probe = bytearray(1)
    return sys.getrefcount(probe)


def reader_count() -> int:
    raw = os.environ.get("H3_NPU_SERIAL_TENSOR_PREFETCH_READERS", "1")
    if raw not in ("1", "2"):
        raise ValueError("H3_NPU_SERIAL_TENSOR_PREFETCH_READERS must be exactly 1 or 2")
    return int(raw)


def _pread_range(fd, offset, length, buffer, counts, lane):
    view = memoryview(buffer)
    while length:
        try:
            count = os.preadv(fd, [view[:min(length, len(buffer))]], offset)
        except InterruptedError:
            continue
        if not count:
            raise EOFError("short tensor pre-read")
        counts[lane] += count
        offset += count
        length -= count


class CurrentTensorReader:
    """One FD, one/two reusable buffers; no retained tensor copies."""

    def __init__(self, path: str, *, max_tensor_bytes=MAX_TENSOR_BYTES, block_bytes=READ_BLOCK_BYTES):
        if not 0 < max_tensor_bytes <= MAX_TENSOR_BYTES:
            raise ValueError("current-tensor pre-read limit must be in (0, 512 MiB]")
        if not 0 < block_bytes <= min(READ_BLOCK_BYTES, max_tensor_bytes):
            raise ValueError("read buffer must be in (0, min(8 MiB, tensor limit)]")
        self.readers = reader_count()
        self._pool = None
        self._parallel_buffers = None
        self.max_tensor_bytes = max_tensor_bytes
        self.block_bytes = block_bytes
        self.file = None
        self.buffer = None
        self.ranges: dict[str, tuple[int, int]] = {}
        self.bytes_read = 0
        self.tensors_read = 0
        self.large_skipped = 0
        self.failed = False
        try:
            self.file = open(path, "rb", buffering=0)
            prefix = self.file.read(8)
            if len(prefix) != 8:
                raise ValueError("short safetensors header length")
            length = struct.unpack("<Q", prefix)[0]
            size = os.fstat(self.file.fileno()).st_size
            if not 0 < length <= MAX_HEADER_BYTES or length > size - 8:
                raise ValueError("header outside bounded pre-read contract")
            # A short ordinary file read is legal; fill the bounded header.
            header = bytearray(length)
            view = memoryview(header)
            pos = 0
            while pos < length:
                count = self.file.readinto(view[pos:])
                if not count:
                    raise EOFError("short safetensors header")
                pos += count
            parsed = json.loads(header)
            if not isinstance(parsed, dict):
                raise ValueError("safetensors header must be an object")
            payload_start = 8 + length
            for name, spec in parsed.items():
                if name == "__metadata__":
                    continue
                offsets = spec.get("data_offsets") if isinstance(spec, dict) else None
                if (not isinstance(offsets, list) or len(offsets) != 2
                        or any(type(value) is not int for value in offsets)):
                    raise ValueError("invalid tensor byte range")
                start, end = offsets
                if not 0 <= start <= end <= size - payload_start:
                    raise ValueError("tensor byte range outside file")
                self.ranges[name] = (payload_start + start, end - start)
        except (OSError, ValueError, EOFError, UnicodeError, OverflowError, MemoryError):
            # This is only a hint. safe_open remains responsible for validating
            # and loading the original file; never substitute a tensor here.
            self.failed = True
            self.close()

    def warm(self, name: str) -> None:
        if self.file is None or name not in self.ranges:
            return
        offset, length = self.ranges[name]
        if length > self.max_tensor_bytes:
            self.large_skipped += 1
            return
        if length == 0:
            return
        try:
            if self.readers == 2:
                self._warm_parallel(offset, length)
                self.tensors_read += 1
                return
            if self.buffer is None:
                self.buffer = bytearray(self.block_bytes)
            self.file.seek(offset)
            view = memoryview(self.buffer)
            remaining = length
            while remaining:
                count = self.file.readinto(view[:min(remaining, self.block_bytes)])
                if not count:
                    raise EOFError("short tensor pre-read")
                remaining -= count
                self.bytes_read += count
            self.tensors_read += 1
        except (OSError, ValueError, EOFError, MemoryError, RuntimeError):
            self.failed = True
            self.close()

    def _warm_parallel(self, offset, length):
        if not hasattr(os, "preadv"):
            raise OSError("two-reader hint requires os.preadv")
        if self._parallel_buffers is None:
            self._parallel_buffers = [bytearray(self.block_bytes), bytearray(self.block_bytes)]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3-current-tensor")
        # Two disjoint ranges of this tensor only; retain no work across yield.
        half = (length + 1) // 2
        counts = [0, 0]
        futures = []
        try:
            for lane, (start, size) in enumerate(((offset, half), (offset + half, length - half))):
                if size:
                    futures.append(self._pool.submit(
                        _pread_range, self.file.fileno(), start, size,
                        self._parallel_buffers[lane], counts, lane,
                    ))
            for future in futures:
                future.result()
        except BaseException:
            # Includes failures during the second submit: the first task may
            # still use this FD. Drain/cancel before outer warm closes anything.
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
            raise
        finally:
            self.bytes_read += sum(counts)

    def close(self) -> None:
        # Never close/reuse the FD or release its buffers while a read is live.
        # Keep the pool reference if shutdown itself is interrupted, so a later
        # close retries the join instead of prematurely closing the FD.
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._parallel_buffers = None
        file = self.file
        self.file = None
        if file is not None:
            try:
                file.close()
            except OSError:
                self.failed = True
        self.buffer = None
        self.ranges.clear()


def prefetch_policy(model: Any, source_prefix: str) -> Callable[[str], bool] | None:
    """Use native encoder name mapping so omitted layers are not pre-read.

    This predicate changes only hints: all original tensor names are yielded.
    Unknown components/encoder states use the original loader unchanged.
    """
    if source_prefix == "transformer." and getattr(model, "transformer", None) is not None:
        return lambda name: True
    if source_prefix != "text_encoder.":
        return None
    encoder = getattr(model, "text_encoder", None)
    mapper = getattr(encoder, "_map_weight_name", None)
    if not callable(mapper) or not getattr(encoder, "is_loaded", False):
        return None
    if getattr(encoder, "quant_config", None) is not None:
        return None
    parameter_names = {name for name, _ in encoder.named_parameters()}

    def wanted(name):
        mapped = mapper(name)
        return mapped is not None and mapped[0] in parameter_names

    return wanted


# ---------------------------------------------------------------------------
# Wave 0: Fast Bounded Async Ring-Buffer Safetensors Weight Loader
# ---------------------------------------------------------------------------


def _is_vision_tower_key(name: str) -> bool:
    return name.startswith(_VISION_KEY_PREFIXES)


def _safetensors_dtype_map() -> dict[str, tuple[Any, int]]:
    import torch

    mapping: dict[str, tuple[Any, int]] = {
        "BOOL": (torch.bool, 1),
        "U8": (torch.uint8, 1),
        "I8": (torch.int8, 1),
        "I16": (torch.int16, 2),
        "F16": (torch.float16, 2),
        "BF16": (torch.bfloat16, 2),
        "I32": (torch.int32, 4),
        "F32": (torch.float32, 4),
        "F64": (torch.float64, 8),
        "I64": (torch.int64, 8),
    }
    for key, attr, size in (
        ("U16", "uint16", 2),
        ("U32", "uint32", 4),
        ("U64", "uint64", 8),
        ("F8_E4M3", "float8_e4m3fn", 1),
        ("F8_E5M2", "float8_e5m2", 1),
    ):
        dt = getattr(torch, attr, None)
        if dt is not None:
            mapping[key] = (dt, size)
    return mapping


def _parse_int_env(name: str, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        value = minimum
    if maximum is not None and value > maximum:
        value = maximum
    return value


def _fadvise_dontneed(fd: int, offset: int, length: int) -> bool:
    if length <= 0 or os.environ.get("H3_NPU_FADVISE_DONTNEED", "1") == "0":
        return False
    fadvise = getattr(os, "posix_fadvise", None)
    advice = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or advice is None:
        return False
    try:
        fadvise(fd, offset, length, advice)
        return True
    except OSError:
        return False


def _resolve_large_tensor_trim_bytes() -> int:
    """Resolve the large-tensor synchronous drain+trim threshold in bytes.

    Uses ``H3_NPU_LARGE_TENSOR_TRIM_MB`` when set (default 768 MiB via
    ``DEFAULT_LARGE_TENSOR_TRIM_MB``); falls back to ``_LARGE_TENSOR_TRIM_BYTES``
    when unset so tests patching the module constant continue to work.
    """
    raw = os.environ.get("H3_NPU_LARGE_TENSOR_TRIM_MB")
    if raw is None or raw == "":
        return _LARGE_TENSOR_TRIM_BYTES
    trim_mb = _parse_int_env(
        "H3_NPU_LARGE_TENSOR_TRIM_MB",
        DEFAULT_LARGE_TENSOR_TRIM_MB,
        minimum=1,
    )
    return trim_mb * 1024 * 1024


def _trim_host_memory(run_gc: bool = True) -> bool:
    """Reclaim freed Python/glibc/jemalloc host pages back to the OS cgroup.

    Set ``run_gc=False`` to purge OS allocator arenas (``malloc_trim(0)`` /
    jemalloc ``arena.4096.purge``) without running an expensive full-heap
    ``gc.collect()`` cycle.
    """
    if run_gc:
        gc.collect()
    trimmed = False
    try:
        libc = ctypes.CDLL("libc.so.6")
        malloc_trim = getattr(libc, "malloc_trim", None)
        if malloc_trim is not None:
            try:
                malloc_trim.argtypes = [ctypes.c_size_t]
                malloc_trim.restype = ctypes.c_int
            except Exception:
                pass
            malloc_trim(0)
            trimmed = True
    except Exception:
        pass
    try:
        proc = ctypes.CDLL(None)
        mallctl = getattr(proc, "mallctl", None)
        if mallctl is not None:
            try:
                mallctl.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                mallctl.restype = ctypes.c_int
            except Exception:
                pass
            mallctl(b"thread.tcache.flush", None, None, None, 0)
            if mallctl(b"arena.4096.purge", None, None, None, 0) == 0:
                trimmed = True
    except Exception:
        pass
    return trimmed


def _preadv_into(fd: int, file_offset: int, buf: bytearray, buf_offset: int, length: int) -> int:
    """Read exactly ``length`` bytes from ``fd`` at ``file_offset`` into ``buf[buf_offset:]``."""
    if length == 0:
        return 0
    view = memoryview(buf)
    written = 0
    use_preadv = hasattr(os, "preadv")
    while written < length:
        chunk = min(length - written, _PREADV_CHUNK_BYTES)
        target = view[buf_offset + written : buf_offset + written + chunk]
        try:
            if use_preadv:
                count = os.preadv(fd, [target], file_offset + written)
            else:
                data = os.pread(fd, chunk, file_offset + written)
                count = len(data)
                if count:
                    target[:count] = data
        except InterruptedError:
            continue
        if count <= 0:
            raise EOFError(
                f"short safetensors read at offset={file_offset + written}, remaining={length - written}"
            )
        written += count
    return written


@dataclasses.dataclass(frozen=True)
class _TensorSpec:
    name: str
    dtype_str: str
    torch_dtype: Any
    shape: tuple[int, ...]
    file_offset: int
    nbytes: int


@dataclasses.dataclass
class _ShardPlan:
    path: str
    file_size: int
    tensors: list[_TensorSpec]
    fallback_safe_open: bool = False


@dataclasses.dataclass
class FastLoaderStats:
    shards_total: int = 0
    shards_pruned_by_index: int = 0
    shards_pruned_by_header: int = 0
    shards_loaded: int = 0
    shards_fallback_safe_open: int = 0
    tensors_yielded: int = 0
    tensors_skipped: int = 0
    bytes_read: int = 0
    peak_ring_bytes: int = 0
    peak_in_flight_bytes: int = 0
    buffers_allocated: int = 0
    buffers_reused: int = 0
    fadvise_calls: int = 0
    host_memory_trims: int = 0
    stagger_shift: int = 0
    rank0_bcast: bool = False
    rank0_bcast_role: str = "none"
    bcast_tensors: int = 0
    bcast_bytes: int = 0


def _build_fast_wanted_policy(model: Any, source_prefix: str, logger: Any) -> Callable[[str], bool]:
    """Build key filter predicate for Wave 0 fast weight loading."""
    if source_prefix != "text_encoder.":
        return lambda _name: True

    skip_vision = os.environ.get("H3_NPU_SKIP_VISION_TOWER") == "1"
    encoder = getattr(model, "text_encoder", None) if model is not None else None
    if encoder is None:
        if skip_vision:
            return lambda name: not _is_vision_tower_key(name)
        return lambda _name: True

    if getattr(encoder, "quant_config", None) is not None:
        return lambda _name: True

    mapper = getattr(encoder, "_map_weight_name", None)
    if callable(mapper) and getattr(encoder, "is_loaded", False):
        parameter_names = {name for name, _ in encoder.named_parameters()}
        encoder_has_vision = any(
            p.startswith(("vision.", "visual.", "vision_tower.")) for p in parameter_names
        )
        apply_skip_vision = skip_vision and (
            not encoder_has_vision or bool(getattr(encoder, "_skip_vision_tower", False))
        )
        if skip_vision and not apply_skip_vision:
            logger.warning(
                "H3_NPU_SKIP_VISION_TOWER=1 requested, but text_encoder still declares vision "
                "parameters; keeping vision keys to satisfy strict weight validation."
            )

        def wanted(name: str) -> bool:
            if apply_skip_vision and _is_vision_tower_key(name):
                return False
            mapped = mapper(name)
            return mapped is not None and mapped[0] in parameter_names

        return wanted

    if skip_vision:
        named_params = getattr(encoder, "named_parameters", None)
        if callable(named_params):
            parameter_names = {name for name, _ in named_params()}
            encoder_has_vision = any(
                p.startswith(("vision.", "visual.", "vision_tower.")) for p in parameter_names
            )
            if encoder_has_vision and not bool(getattr(encoder, "_skip_vision_tower", False)):
                logger.warning(
                    "H3_NPU_SKIP_VISION_TOWER=1 requested, but text_encoder still declares vision "
                    "parameters; keeping vision keys to satisfy strict weight validation."
                )
                return lambda _name: True
        return lambda name: not _is_vision_tower_key(name)

    return lambda _name: True


def _load_sibling_index_weight_map(files: list[str]) -> dict[str, list[str]] | None:
    """Return shard_basename -> list[tensor_name] if a sibling index covers ``files``."""
    if not files:
        return None
    dirs = {os.path.dirname(os.path.abspath(f)) for f in files}
    if len(dirs) != 1:
        return None
    shard_dir = next(iter(dirs))
    basenames = {os.path.basename(f) for f in files}
    for index_name in _INDEX_FILENAMES:
        index_path = os.path.join(shard_dir, index_name)
        if not os.path.isfile(index_path):
            continue
        try:
            with open(index_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, ValueError):
            continue
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            continue
        by_shard: dict[str, list[str]] = {}
        valid = True
        for tensor_name, shard_rel in weight_map.items():
            if not isinstance(tensor_name, str) or not isinstance(shard_rel, str):
                valid = False
                break
            by_shard.setdefault(os.path.basename(shard_rel), []).append(tensor_name)
        if valid and basenames.issubset(by_shard.keys()):
            return by_shard
    return None


def _inspect_safetensors_header(
    path: str,
    wanted: Callable[[str], bool],
    dtype_map: dict[str, tuple[Any, int]],
) -> tuple[_ShardPlan, int]:
    """Read only the JSON header of ``path`` and return (_ShardPlan, skipped_key_count)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        if file_size < 8:
            return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0
        prefix = bytearray(8)
        _preadv_into(fd, 0, prefix, 0, 8)
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > MAX_HEADER_BYTES or header_len > file_size - 8:
            return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0
        header_buf = bytearray(header_len)
        _preadv_into(fd, 8, header_buf, 0, header_len)
        parsed = json.loads(header_buf)
        if not isinstance(parsed, dict):
            return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0

        payload_start = 8 + header_len
        tensors: list[_TensorSpec] = []
        skipped = 0
        for name, spec in parsed.items():
            if name == "__metadata__":
                continue
            if not isinstance(spec, dict):
                return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0
            if not wanted(name):
                skipped += 1
                continue
            dtype_str = spec.get("dtype")
            shape = spec.get("shape")
            offsets = spec.get("data_offsets")
            if (
                not isinstance(dtype_str, str)
                or dtype_str not in dtype_map
                or not isinstance(shape, list)
                or any(type(d) is not int or d < 0 for d in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(v) is not int for v in offsets)
            ):
                return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0
            start, end = offsets
            if not 0 <= start <= end <= file_size - payload_start:
                return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0
            torch_dtype, elem_size = dtype_map[dtype_str]
            numel = 1
            for dim in shape:
                numel *= dim
            nbytes = end - start
            if nbytes != numel * elem_size:
                return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0
            tensors.append(
                _TensorSpec(
                    name=name,
                    dtype_str=dtype_str,
                    torch_dtype=torch_dtype,
                    shape=tuple(shape),
                    file_offset=payload_start + start,
                    nbytes=nbytes,
                )
            )
        # Sequential offset order avoids random NAS seeks and enables streaming fadvise.
        tensors.sort(key=lambda s: (s.file_offset, s.name))
        return _ShardPlan(path=path, file_size=file_size, tensors=tensors), skipped
    except (OSError, ValueError, EOFError, UnicodeError, OverflowError):
        try:
            file_size = os.path.getsize(path)
        except OSError:
            file_size = 0
        return _ShardPlan(path=path, file_size=file_size, tensors=[], fallback_safe_open=True), 0
    finally:
        os.close(fd)


def _stagger_shards_for_rank(plans: list[_ShardPlan]) -> tuple[list[_ShardPlan], int]:
    """Rotate shard order across distributed ranks when H3_NPU_STAGGER_SHARDS=1."""
    if os.environ.get("H3_NPU_STAGGER_SHARDS") != "1" or len(plans) <= 1:
        return plans, 0
    try:
        import torch

        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return plans, 0
        world_size = torch.distributed.get_world_size()
        if world_size <= 1:
            return plans, 0
        rank = torch.distributed.get_rank()
    except Exception:
        return plans, 0
    shift = (len(plans) * (rank % world_size)) // world_size
    if shift == 0:
        return plans, 0
    return plans[shift:] + plans[:shift], shift


class _BoundedRingPool:
    """Thread-safe bounded memory budget and refcount-verified reusable bytearray pool.

    Enforces two invariants:
    1. `in_flight_bytes + pooled_bytes <= cap_bytes` whenever `nbytes <= cap_bytes`.
       For single tensors with `nbytes > cap_bytes`, waits until `in_flight_bytes == 0`
       and evicts the idle pool so peak memory never exceeds `max(cap_bytes, nbytes)`.
    2. A `bytearray` is ONLY reused after `sys.getrefcount(buf) == _sole_rc`, so any
       tensor retained by a consumer (e.g., `dict(iterator)`) can never be overwritten.
    """

    def __init__(self, cap_bytes: int, stats: FastLoaderStats) -> None:
        self.cap_bytes = max(1, cap_bytes)
        self.stats = stats
        self._sole_rc = _sole_bytearray_refcount()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._in_flight_bytes = 0
        self._pooled_bytes = 0
        self._free_pool: list[bytearray] = []
        self._standby_buf: bytearray | None = None
        self._pending_recycle: collections.deque[tuple[bytearray, int]] = collections.deque()
        self._stopped = False

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._free_pool.clear()
            self._standby_buf = None
            self._pending_recycle.clear()
            self._pooled_bytes = 0
            self._cv.notify_all()

    def _pop_eviction_victim_locked(self, deficit: int, *, max_size_exclusive: int | None = None) -> bytearray | None:
        """Choose the least-disruptive idle buffer to evict for ``deficit`` bytes.

        Prefers the smallest eligible buffer with ``len >= deficit`` (single-pop eviction
        that avoids wiping out unrelated small or huge buffers); otherwise pops the largest
        eligible buffer to satisfy the deficit in minimal evictions.
        """
        best_ge_idx = -1
        best_ge_len = 0
        largest_idx = -1
        largest_len = -1
        for idx, candidate in enumerate(self._free_pool):
            clen = len(candidate)
            if max_size_exclusive is not None and clen >= max_size_exclusive:
                continue
            if clen >= deficit and (best_ge_idx == -1 or clen < best_ge_len):
                best_ge_idx = idx
                best_ge_len = clen
            if clen > largest_len:
                largest_idx = idx
                largest_len = clen
        victim_idx = best_ge_idx if best_ge_idx != -1 else largest_idx
        if victim_idx == -1:
            return None
        dropped = self._free_pool.pop(victim_idx)
        self._pooled_bytes -= len(dropped)
        return dropped

    def _admit_free_buffer_locked(self, buf: bytearray) -> None:
        """Admit a refcount-verified sole-owned buffer into ``_free_pool`` or ``_standby_buf``."""
        size = len(buf)
        if size == 0 or size > self.cap_bytes:
            return
        if self._in_flight_bytes + self._pooled_bytes + size <= self.cap_bytes:
            self._free_pool.append(buf)
            self._pooled_bytes += size
            return
        # If `buf` fits with current `_in_flight_bytes`, prefer keeping a larger
        # reusable buffer (e.g. 411 MiB DiT weight) over strictly smaller idle buffers.
        if self._in_flight_bytes + size <= self.cap_bytes:
            smaller_total = sum(len(b) for b in self._free_pool if len(b) < size)
            if self._in_flight_bytes + (self._pooled_bytes - smaller_total) + size <= self.cap_bytes:
                while self._free_pool:
                    deficit = self._in_flight_bytes + self._pooled_bytes + size - self.cap_bytes
                    if deficit <= 0:
                        break
                    dropped = self._pop_eviction_victim_locked(deficit, max_size_exclusive=size)
                    if dropped is None:
                        break
                    if self._standby_buf is None or len(dropped) > len(self._standby_buf):
                        self._standby_buf = dropped
                if self._in_flight_bytes + self._pooled_bytes + size <= self.cap_bytes:
                    self._free_pool.append(buf)
                    self._pooled_bytes += size
                    return
        # `_in_flight_bytes` is temporarily too high to admit `buf` into `_free_pool`
        # right now. Keep the single largest sole-owned buffer in `_standby_buf` so it
        # survives across small-tensor yields instead of munmap+re-faulting on every block.
        if self._standby_buf is None or size > len(self._standby_buf):
            self._standby_buf = buf

    def _sweep_pending_locked(self, *, increment_age: bool = False) -> None:
        """Move unreferenced previously-yielded buffers into the free pool."""
        if self._standby_buf is not None:
            standby = self._standby_buf
            self._standby_buf = None
            self._admit_free_buffer_locked(standby)
        remaining: collections.deque[tuple[bytearray, int]] = collections.deque()
        while self._pending_recycle:
            buf, age = self._pending_recycle.popleft()
            if sys.getrefcount(buf) == self._sole_rc:
                self._admit_free_buffer_locked(buf)
            else:
                next_age = age + 1 if increment_age else age
                if next_age <= 3:
                    # A `for name, tensor in it:` loop holds the previously yielded tensor
                    # until the *next* yield returns; survive up to 3 yields before
                    # assuming the caller permanently retained the tensor.
                    remaining.append((buf, next_age))
            # If still referenced after 3 yields (consumer retained tensor), detach it
            # permanently so its bytes are never overwritten.
        self._pending_recycle = remaining

    def _evict_pool_locked(self, needed_bytes: int) -> None:
        while self._free_pool:
            deficit = self._in_flight_bytes + self._pooled_bytes + needed_bytes - self.cap_bytes
            if deficit <= 0:
                break
            dropped = self._pop_eviction_victim_locked(deficit)
            if dropped is None:
                break
            if self._standby_buf is None or len(dropped) > len(self._standby_buf):
                self._standby_buf = dropped

    def _update_peaks_locked(self) -> None:
        total = self._in_flight_bytes + self._pooled_bytes
        if self._in_flight_bytes > self.stats.peak_in_flight_bytes:
            self.stats.peak_in_flight_bytes = self._in_flight_bytes
        if total > self.stats.peak_ring_bytes:
            self.stats.peak_ring_bytes = total

    def acquire(self, nbytes: int) -> bytearray | None:
        """Reserve ``nbytes`` of in-flight capacity and return a writable bytearray.

        Returns ``None`` if stopped before acquisition succeeds.
        """
        if nbytes == 0:
            return bytearray(0)

        with self._cv:
            while True:
                if self._stopped:
                    return None
                self._sweep_pending_locked()
                if nbytes > self.cap_bytes:
                    # Oversized single tensor: drain all in-flight and idle buffers first.
                    self._standby_buf = None
                    if self._in_flight_bytes == 0:
                        self._free_pool.clear()
                        self._pooled_bytes = 0
                        self._in_flight_bytes += nbytes
                        self.stats.buffers_allocated += 1
                        self._update_peaks_locked()
                        return bytearray(nbytes)
                else:
                    if self._in_flight_bytes == 0 or self._in_flight_bytes + nbytes <= self.cap_bytes:
                        # Best-fit reuse from free pool (always picking smallest `clen >= nbytes`).
                        # For substantial tensors (>= cap/8, e.g. 103/205/308/411 MiB DiT weights
                        # under a 512 MiB ring), allow up to 4.25x so 103 MiB out_proj / 205 MiB fc2
                        # / 308 MiB qkv reuse an idle 308–411 MiB buffer instead of page-faulting
                        # fresh bytearrays. For tiny tensors (< cap/8, e.g. 16 KiB norms), keep a
                        # tight ceiling so they never hijack a large buffer.
                        best_idx = -1
                        best_len = 0
                        if nbytes >= (self.cap_bytes >> 3):
                            max_acceptable = max(nbytes * 4 + (nbytes >> 2), nbytes + 1024 * 1024)
                        else:
                            max_acceptable = max(
                                nbytes * 2,
                                nbytes + min(1024 * 1024, max(64 * 1024, self.cap_bytes >> 4)),
                            )
                        for idx, candidate in enumerate(self._free_pool):
                            clen = len(candidate)
                            if nbytes <= clen <= max_acceptable:
                                if best_idx == -1 or clen < best_len:
                                    best_idx = idx
                                    best_len = clen
                        # Eviction-avoidance fallback: if allocating `nbytes` would still force
                        # evicting idle pool buffers, allow up to 5x reuse for mid-sized tensors.
                        if best_idx == -1 and (
                            self._in_flight_bytes + self._pooled_bytes + nbytes > self.cap_bytes
                        ):
                            max_evict_reuse = max(nbytes * 5, nbytes + 1024 * 1024)
                            for idx, candidate in enumerate(self._free_pool):
                                clen = len(candidate)
                                if nbytes <= clen <= max_evict_reuse:
                                    if best_idx == -1 or clen < best_len:
                                        best_idx = idx
                                        best_len = clen
                        if best_idx != -1:
                            buf = self._free_pool.pop(best_idx)
                            self._pooled_bytes -= len(buf)
                            # Reserve actual buffer length so total ring RAM stays <= cap.
                            self._in_flight_bytes += len(buf)
                            self.stats.buffers_reused += 1
                            self._update_peaks_locked()
                            return buf
                        self._evict_pool_locked(nbytes)
                        self._in_flight_bytes += nbytes
                        self.stats.buffers_allocated += 1
                        self._update_peaks_locked()
                        return bytearray(nbytes)
                self._cv.wait(timeout=0.05)

    def release_after_dequeue(self, buf: bytearray, reserved_bytes: int, *, recycle: bool = True) -> None:
        """Release in-flight budget and stage ``buf`` for refcount-checked recycling."""
        with self._cv:
            self._in_flight_bytes = max(0, self._in_flight_bytes - reserved_bytes)
            if recycle and len(buf) > 0:
                self._pending_recycle.append((buf, 0))
            self._sweep_pending_locked(increment_age=True)
            self._cv.notify_all()

    def release_budget(self, reserved_bytes: int) -> None:
        """Release in-flight budget without retaining any buffer for recycling."""
        with self._cv:
            self._in_flight_bytes = max(0, self._in_flight_bytes - reserved_bytes)
            self._sweep_pending_locked(increment_age=True)
            self._cv.notify_all()

    def sweep(self) -> None:
        """Sweep pending recycled buffers after a consumer yield completes."""
        with self._cv:
            self._sweep_pending_locked()
            self._cv.notify_all()


class _OpenShardState:
    """Tracks FD lifecycle and contiguous POSIX_FADV_DONTNEED progress for one shard."""

    def __init__(self, plan: _ShardPlan, stats: FastLoaderStats) -> None:
        self.plan = plan
        self.stats = stats
        self.fd: int | None = os.open(plan.path, os.O_RDONLY)
        self._lock = threading.Lock()
        self._remaining = len(plan.tensors)
        self._completed = [False] * len(plan.tensors)
        self._frontier_idx = 0
        self._last_fadvise_end = 0

    def mark_tensor_read(self, tensor_idx: int) -> None:
        with self._lock:
            if self.fd is None:
                return
            self._completed[tensor_idx] = True
            self._remaining -= 1
            while self._frontier_idx < len(self._completed) and self._completed[self._frontier_idx]:
                self._frontier_idx += 1
            if self._remaining == 0:
                if _fadvise_dontneed(self.fd, 0, self.plan.file_size):
                    self.stats.fadvise_calls += 1
                fd = self.fd
                self.fd = None
                os.close(fd)
                return
            if self._frontier_idx > 0:
                last_done = self.plan.tensors[self._frontier_idx - 1]
                contiguous_end = last_done.file_offset + last_done.nbytes
                if contiguous_end - self._last_fadvise_end >= _FADVISE_STRIDE_BYTES:
                    if _fadvise_dontneed(
                        self.fd,
                        self._last_fadvise_end,
                        contiguous_end - self._last_fadvise_end,
                    ):
                        self.stats.fadvise_calls += 1
                    self._last_fadvise_end = contiguous_end

    def force_close(self) -> None:
        with self._lock:
            fd = self.fd
            self.fd = None
            if fd is not None:
                try:
                    if _fadvise_dontneed(fd, 0, self.plan.file_size):
                        self.stats.fadvise_calls += 1
                finally:
                    os.close(fd)


class _BoundedAsyncSafetensorsPrefetcher:
    """Overlaps multi-threaded `os.preadv` NAS reads with consumer H2D / weight transforms."""

    def __init__(
        self,
        plans: list[_ShardPlan],
        *,
        ring_cap_bytes: int,
        num_workers: int,
        stats: FastLoaderStats,
        large_tensor_trim_bytes: int | None = None,
    ) -> None:
        self._plans = plans
        self._ring_cap_bytes = ring_cap_bytes
        self._large_tensor_trim_bytes = (
            _resolve_large_tensor_trim_bytes()
            if large_tensor_trim_bytes is None
            else max(1, large_tensor_trim_bytes)
        )
        self._num_workers = max(1, num_workers)
        self._stats = stats
        self._pool = _BoundedRingPool(ring_cap_bytes, stats)
        self._stop_event = threading.Event()
        self._ready_lock = threading.Lock()
        self._ready_cv = threading.Condition(self._ready_lock)
        self._ready_queue: collections.deque[Any] = collections.deque()
        self._producer_done = False
        self._producer_error: BaseException | None = None
        self._open_shards_lock = threading.Lock()
        self._open_shards: list[_OpenShardState] = []
        self._io_executor = ThreadPoolExecutor(
            max_workers=self._num_workers,
            thread_name_prefix="h3-fast-io",
        )
        self._producer_thread = threading.Thread(
            target=self._produce,
            name="h3-fast-prefetch-coord",
            daemon=True,
        )

    def _read_tensor_task(
        self,
        shard_state: _OpenShardState,
        tensor_idx: int,
        spec: _TensorSpec,
        buf: bytearray,
    ) -> int:
        if self._stop_event.is_set():
            return 0
        fd = shard_state.fd
        if fd is None:
            raise OSError(f"shard closed before reading {spec.name}")
        nbytes = _preadv_into(fd, spec.file_offset, buf, 0, spec.nbytes)
        shard_state.mark_tensor_read(tensor_idx)
        return nbytes

    def _read_tensor_parallel(
        self,
        shard_state: _OpenShardState,
        tensor_idx: int,
        spec: _TensorSpec,
        buf: bytearray,
    ) -> Future[int]:
        """Stripe a large tensor across worker threads into disjoint slices of ``buf``."""
        lanes = min(self._num_workers, max(1, (spec.nbytes + READ_BLOCK_BYTES - 1) // READ_BLOCK_BYTES))
        if lanes <= 1 or spec.nbytes < _PARALLEL_TENSOR_MIN_BYTES:
            return self._io_executor.submit(self._read_tensor_task, shard_state, tensor_idx, spec, buf)

        fd = shard_state.fd
        if fd is None:
            fut: Future[int] = Future()
            fut.set_exception(OSError(f"shard closed before reading {spec.name}"))
            return fut

        stripe = (spec.nbytes + lanes - 1) // lanes
        sub_futures: list[Future[int]] = []
        for lane in range(lanes):
            rel_start = lane * stripe
            if rel_start >= spec.nbytes:
                break
            rel_len = min(stripe, spec.nbytes - rel_start)
            sub_futures.append(
                self._io_executor.submit(
                    _preadv_into,
                    fd,
                    spec.file_offset + rel_start,
                    buf,
                    rel_start,
                    rel_len,
                )
            )

        agg: Future[int] = Future()
        remaining = [len(sub_futures)]
        total_read = [0]
        failed: list[BaseException | None] = [None]
        agg_lock = threading.Lock()

        def _on_stripe_done(sf: Future[int]) -> None:
            with agg_lock:
                try:
                    total_read[0] += sf.result()
                except BaseException as exc:
                    if failed[0] is None:
                        failed[0] = exc
                remaining[0] -= 1
                if remaining[0] == 0:
                    if failed[0] is not None:
                        agg.set_exception(failed[0])
                    else:
                        try:
                            shard_state.mark_tensor_read(tensor_idx)
                        except BaseException as exc:
                            agg.set_exception(exc)
                        else:
                            agg.set_result(total_read[0])

        for sf in sub_futures:
            sf.add_done_callback(_on_stripe_done)
        return agg

    def _enqueue(self, item: Any) -> None:
        with self._ready_cv:
            self._ready_queue.append(item)
            self._ready_cv.notify()

    def _produce(self) -> None:
        try:
            for plan in self._plans:
                if self._stop_event.is_set():
                    break
                if plan.fallback_safe_open:
                    self._enqueue(("fallback_shard", plan))
                    continue
                if not plan.tensors:
                    continue
                shard_state = _OpenShardState(plan, self._stats)
                with self._open_shards_lock:
                    self._open_shards.append(shard_state)
                for tensor_idx, spec in enumerate(plan.tensors):
                    if self._stop_event.is_set():
                        break
                    if spec.nbytes == 0:
                        shard_state.mark_tensor_read(tensor_idx)
                        fut: Future[int] = Future()
                        fut.set_result(0)
                        self._enqueue(("tensor", spec, bytearray(0), 0, fut))
                        continue
                    buf = self._pool.acquire(spec.nbytes)
                    if buf is None:
                        break
                    reserved_bytes = len(buf)
                    try:
                        fut = self._read_tensor_parallel(shard_state, tensor_idx, spec, buf)
                    except BaseException:
                        self._pool.release_after_dequeue(buf, reserved_bytes, recycle=False)
                        buf = None
                        raise
                    self._enqueue(("tensor", spec, buf, reserved_bytes, fut))
                    buf = None
                    fut = None
        except BaseException as exc:
            self._producer_error = exc
        finally:
            with self._ready_cv:
                self._producer_done = True
                self._ready_cv.notify_all()

    def iter_tensors(self, wanted: Callable[[str], bool]) -> Iterator[tuple[str, Any]]:
        import torch

        self._producer_thread.start()
        pending_large_trim = False
        try:
            while True:
                with self._ready_cv:
                    while not self._ready_queue and not self._producer_done:
                        self._ready_cv.wait(timeout=0.05)
                    if not self._ready_queue:
                        if self._producer_error is not None:
                            raise self._producer_error
                        break
                    item = self._ready_queue.popleft()

                kind = item[0]
                if kind == "fallback_shard":
                    plan: _ShardPlan = item[1]
                    item = None
                    self._stats.shards_fallback_safe_open += 1
                    from safetensors import safe_open

                    with safe_open(plan.path, framework="pt") as handle:
                        for name in handle.keys():
                            if not wanted(name):
                                self._stats.tensors_skipped += 1
                                continue
                            tensor = handle.get_tensor(name)
                            nbytes = tensor.numel() * tensor.element_size()
                            self._stats.tensors_yielded += 1
                            try:
                                yield name, tensor
                            finally:
                                del tensor
                                if pending_large_trim:
                                    pending_large_trim = False
                                    _trim_host_memory(run_gc=True)
                                    self._stats.host_memory_trims += 1
                                if nbytes > self._large_tensor_trim_bytes:
                                    _trim_host_memory(run_gc=False)
                                    self._stats.host_memory_trims += 1
                                    pending_large_trim = True
                    continue

                _, spec, buf, reserved_bytes, fut = item
                item = None
                is_large = spec.nbytes > self._large_tensor_trim_bytes
                hold_budget_across_yield = is_large or reserved_bytes > self._ring_cap_bytes
                budget_released = False
                try:
                    nread = fut.result()
                    fut = None
                    self._stats.bytes_read += nread
                    if spec.nbytes == 0:
                        tensor = torch.empty(spec.shape, dtype=spec.torch_dtype)
                    else:
                        tensor = (
                            torch.frombuffer(buf, dtype=torch.uint8, count=spec.nbytes)
                            .view(spec.torch_dtype)
                            .reshape(spec.shape)
                        )
                except BaseException:
                    fut = None
                    self._pool.release_after_dequeue(buf, reserved_bytes, recycle=False)
                    buf = None
                    budget_released = True
                    raise
                self._stats.tensors_yielded += 1
                if not hold_budget_across_yield:
                    # Release producer ring budget right before `yield`; `buf` stays pinned
                    # in `_pending_recycle` and is only reused once `sys.getrefcount(buf) == sole_rc`.
                    self._pool.release_after_dequeue(buf, reserved_bytes, recycle=True)
                    buf = None
                    budget_released = True
                try:
                    yield spec.name, tensor
                finally:
                    del tensor
                    if pending_large_trim:
                        # The yield above overwrote the caller's loop variable from the
                        # previous large tensor, so its oversized buffer is now freed.
                        pending_large_trim = False
                        _trim_host_memory(run_gc=True)
                        self._stats.host_memory_trims += 1
                    if not budget_released:
                        sole_owned = buf is not None and sys.getrefcount(buf) == self._pool._sole_rc
                        buf = None
                        if is_large:
                            if sole_owned:
                                _trim_host_memory(run_gc=True)
                                self._stats.host_memory_trims += 1
                            else:
                                # Caller's `for` loop still holds the yielded tensor until the
                                # next yield returns; trim once that reference is dropped.
                                pending_large_trim = True
                        self._pool.release_budget(reserved_bytes)
                        budget_released = True
        finally:
            self.close()
            if pending_large_trim:
                _trim_host_memory(run_gc=True)
                self._stats.host_memory_trims += 1

    def close(self) -> None:
        self._stop_event.set()
        self._pool.stop()
        with self._ready_cv:
            self._ready_cv.notify_all()
        if self._producer_thread.is_alive():
            self._producer_thread.join(timeout=30.0)
        # Wait for in-flight preadv tasks BEFORE closing shard FDs!
        self._io_executor.shutdown(wait=True, cancel_futures=True)
        with self._open_shards_lock:
            for shard_state in self._open_shards:
                shard_state.force_close()
            self._open_shards.clear()
        with self._ready_cv:
            self._ready_queue.clear()


@dataclasses.dataclass(frozen=True)
class _BcastContext:
    group: Any
    group_rank: int
    group_world: int
    src_global_rank: int
    device: Any
    backend: str


def _unwrap_process_group(candidate: Any) -> Any:
    if candidate is None:
        return None
    # vLLM / vLLM-Omni GroupCoordinator (and _SingleRankEncoderGroup) expose `.device_group`.
    if hasattr(candidate, "device_group"):
        return getattr(candidate, "device_group", None)
    return candidate


def _release_device_cache(device: Any) -> None:
    if device is None:
        return
    dev_type = getattr(device, "type", str(device))
    try:
        import torch

        if dev_type == "npu":
            npu_mod = getattr(torch, "npu", None)
            if npu_mod is not None:
                sync = getattr(npu_mod, "synchronize", None)
                if callable(sync):
                    sync()
                empty = getattr(npu_mod, "empty_cache", None)
                if callable(empty):
                    empty()
        elif dev_type == "cuda":
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_bcast_group(model: Any, source_prefix: str) -> _BcastContext | None:
    """Resolve a collective broadcast group for Rank-0 single-read weight loading.

    Returns ``None`` whenever broadcast loading is disabled, distributed is not
    initialized, the component group has ``world_size <= 1``, ``text_encoder.``
    does not cover the world group without an explicit ``text_encoder_group``,
    or the backend/device is not an approved collective transport.
    """
    if os.environ.get("H3_NPU_RANK0_BCAST_LOAD", "1") != "1":
        return None
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        return None
    if not (dist.is_available() and dist.is_initialized()):
        return None

    raw_group: Any = None
    group: Any = None
    if source_prefix == "text_encoder.":
        raw_group = getattr(model, "text_encoder_group", None) if model is not None else None
        if raw_group is not None and getattr(raw_group, "world_size", None) == 1:
            return None
        group = _unwrap_process_group(raw_group)
        if group is None:
            te_tp_size = getattr(model, "text_encoder_tp_size", None) if model is not None else None
            try:
                world_size = int(dist.get_world_size())
            except Exception:
                return None
            # Only fall back to WORLD when the model explicitly proves every world
            # rank loads text_encoder; prevents deadlocks when text_encoder_tp_size < world_size.
            if te_tp_size is not None and int(te_tp_size) == world_size and world_size > 1:
                group = dist.group.WORLD
            else:
                return None
    elif source_prefix == "transformer.":
        try:
            import vllm.distributed as vllm_dist

            get_tp = getattr(vllm_dist, "get_tp_group", None)
            if callable(get_tp):
                raw_group = get_tp()
                group = _unwrap_process_group(raw_group)
        except Exception:
            raw_group = None
            group = None
        if group is None:
            try:
                if int(dist.get_world_size()) > 1:
                    group = dist.group.WORLD
            except Exception:
                return None
    else:
        return None

    if group is None:
        return None

    try:
        group_world = int(dist.get_world_size(group))
        group_rank = int(dist.get_rank(group))
    except Exception:
        return None
    if group_world <= 1 or group_rank < 0:
        return None

    src_global_rank: int | None = None
    get_global_rank = getattr(dist, "get_global_rank", None)
    if callable(get_global_rank):
        try:
            src_global_rank = int(get_global_rank(group, 0))
        except Exception:
            src_global_rank = None
    if src_global_rank is None:
        ranks = getattr(raw_group, "ranks", None) if raw_group is not None else None
        if isinstance(ranks, (list, tuple)) and ranks:
            src_global_rank = int(ranks[0])
        elif group is dist.group.WORLD:
            src_global_rank = 0
        else:
            return None

    try:
        backend = str(dist.get_backend(group)).lower()
    except Exception:
        return None

    allow_cpu = os.environ.get("H3_NPU_RANK0_BCAST_ALLOW_CPU") == "1"
    npu_mod = getattr(torch, "npu", None)
    has_npu = (
        npu_mod is not None
        and callable(getattr(npu_mod, "is_available", None))
        and bool(npu_mod.is_available())
    )
    has_cuda = (
        callable(getattr(torch.cuda, "is_available", None))
        and bool(torch.cuda.is_available())
    )

    if "hccl" in backend:
        if has_npu:
            device = torch.device(f"npu:{int(npu_mod.current_device())}")
        elif allow_cpu:
            device = torch.device("cpu")
        else:
            return None
    elif "nccl" in backend:
        if has_cuda:
            device = torch.device(f"cuda:{int(torch.cuda.current_device())}")
        elif allow_cpu:
            device = torch.device("cpu")
        else:
            return None
    elif "gloo" in backend:
        if not allow_cpu:
            return None
        device = torch.device("cpu")
    else:
        return None

    return _BcastContext(
        group=group,
        group_rank=group_rank,
        group_world=group_world,
        src_global_rank=src_global_rank,
        device=device,
        backend=backend,
    )


def _compute_manifest_signature(plans: list[_ShardPlan]) -> tuple[bool, str]:
    can_bcast = len(plans) > 0 and all(not p.fallback_safe_open for p in plans)
    if not can_bcast:
        return False, ""
    manifest = [
        (os.path.basename(p.path), spec.name, spec.dtype_str, list(spec.shape), spec.nbytes)
        for p in plans
        for spec in p.tensors
    ]
    payload = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return True, hashlib.sha256(payload).hexdigest()


def _negotiate_rank0_bcast(
    plans: list[_ShardPlan],
    bcast_ctx: _BcastContext,
    source_prefix: str,
    logger: Any,
) -> bool:
    """Run deterministic all-rank manifest consensus to guarantee zero deadlocks."""
    import torch.distributed as dist

    can_bcast, manifest_sig = _compute_manifest_signature(plans)
    gathered: list[Any] = [None] * bcast_ctx.group_world
    try:
        dist.all_gather_object(gathered, (can_bcast, manifest_sig), group=bcast_ctx.group)
    except Exception as exc:
        logger.warning(
            "H3 rank0 broadcast manifest consensus failed for %s (%s); "
            "falling back to independent prefetcher.",
            source_prefix,
            exc,
        )
        return False

    all_can = all(isinstance(item, tuple) and len(item) == 2 and item[0] is True for item in gathered)
    sigs = {item[1] for item in gathered if isinstance(item, tuple) and len(item) == 2}
    if all_can and len(sigs) == 1:
        return True

    logger.warning(
        "H3 rank0 broadcast disabled for %s due to manifest mismatch or fallback_safe_open "
        "(all_can=%s unique_sigs=%d); falling back to independent prefetcher.",
        source_prefix,
        all_can,
        len(sigs),
    )
    return False


class _BcastRecvBufferPool:
    """Refcount-safe reusable CPU bytearray cache for non-zero broadcast ranks.

    Reuses at most two sole-owned bytearrays (e.g. one large weight buffer and
    one small norm/bias buffer) while guaranteeing any tensor retained by a
    consumer (such as ``dict(iterator)``) is never overwritten.
    """

    def __init__(self, max_cached_bytes: int, stats: FastLoaderStats) -> None:
        self._max_cached_bytes = max(1, max_cached_bytes)
        self._stats = stats
        self._sole_rc = _sole_bytearray_refcount()
        self._free_bufs: list[bytearray] = []
        self._pending: collections.deque[tuple[bytearray, int]] = collections.deque()

    def _admit_free(self, buf: bytearray) -> None:
        size = len(buf)
        if size == 0 or size > self._max_cached_bytes:
            return
        self._free_bufs.append(buf)
        if len(self._free_bufs) > 2:
            smallest_idx = min(range(len(self._free_bufs)), key=lambda i: len(self._free_bufs[i]))
            self._free_bufs.pop(smallest_idx)

    def sweep(self, *, increment_age: bool = False) -> None:
        remaining: collections.deque[tuple[bytearray, int]] = collections.deque()
        while self._pending:
            buf, age = self._pending.popleft()
            if sys.getrefcount(buf) == self._sole_rc:
                self._admit_free(buf)
            else:
                next_age = age + 1 if increment_age else age
                if next_age <= 2:
                    remaining.append((buf, next_age))
        self._pending = remaining

    def acquire(self, nbytes: int) -> bytearray:
        if nbytes == 0:
            return bytearray(0)
        self.sweep(increment_age=True)
        if nbytes > self._max_cached_bytes:
            self._free_bufs.clear()
            self._stats.buffers_allocated += 1
            return bytearray(nbytes)
        best_idx = -1
        best_len = 0
        if nbytes >= 1024 * 1024:
            max_acceptable = max(nbytes * 5, nbytes + 1024 * 1024)
        else:
            max_acceptable = max(nbytes * 2, nbytes + 256 * 1024)
        for idx, candidate in enumerate(self._free_bufs):
            clen = len(candidate)
            if nbytes <= clen <= max_acceptable:
                if best_idx == -1 or clen < best_len:
                    best_idx = idx
                    best_len = clen
        if best_idx != -1:
            buf = self._free_bufs.pop(best_idx)
            self._stats.buffers_reused += 1
            return buf
        self._stats.buffers_allocated += 1
        return bytearray(nbytes)

    def recycle(self, buf: bytearray, *, sole_owned: bool) -> None:
        size = len(buf)
        if size == 0 or size > self._max_cached_bytes:
            return
        if sole_owned:
            self._admit_free(buf)
        else:
            self._pending.append((buf, 0))

    def clear(self) -> None:
        self._free_bufs.clear()
        self._pending.clear()


def _iter_rank0_bcast_src(
    prefetcher: _BoundedAsyncSafetensorsPrefetcher,
    wanted: Callable[[str], bool],
    bcast_ctx: _BcastContext,
    large_tensor_trim_bytes: int,
    stats: FastLoaderStats,
) -> Iterator[tuple[str, Any]]:
    import torch
    import torch.distributed as dist

    dev_stage: Any = None
    dev_view: Any = None
    try:
        for name, cpu_tensor in prefetcher.iter_tensors(wanted):
            nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
            if nbytes > 0:
                cpu_u8 = cpu_tensor.contiguous().reshape(-1).view(torch.uint8)
                if dev_stage is None or dev_stage.numel() < nbytes:
                    dev_view = None
                    dev_stage = None
                    dev_stage = torch.empty((nbytes,), dtype=torch.uint8, device=bcast_ctx.device)
                dev_view = dev_stage[:nbytes]
                dev_view.copy_(cpu_u8, non_blocking=False)
                dist.broadcast(dev_view, src=bcast_ctx.src_global_rank, group=bcast_ctx.group)
                stats.bcast_tensors += 1
                stats.bcast_bytes += nbytes
                dev_view = None
                del cpu_u8
                if nbytes > large_tensor_trim_bytes:
                    dev_stage = None
                    _release_device_cache(bcast_ctx.device)
            try:
                yield name, cpu_tensor
            finally:
                del cpu_tensor
    finally:
        dev_view = None
        dev_stage = None
        _release_device_cache(bcast_ctx.device)


def _iter_rank0_bcast_dst(
    plans: list[_ShardPlan],
    bcast_ctx: _BcastContext,
    large_tensor_trim_bytes: int,
    stats: FastLoaderStats,
) -> Iterator[tuple[str, Any]]:
    import torch
    import torch.distributed as dist

    dev_stage: Any = None
    dev_view: Any = None
    recv_pool = _BcastRecvBufferPool(large_tensor_trim_bytes, stats)
    pending_large_trim = False
    try:
        for plan in plans:
            for spec in plan.tensors:
                if spec.nbytes == 0:
                    stats.tensors_yielded += 1
                    tensor = torch.empty(spec.shape, dtype=spec.torch_dtype)
                    try:
                        yield spec.name, tensor
                    finally:
                        del tensor
                        if pending_large_trim:
                            pending_large_trim = False
                            _trim_host_memory(run_gc=True)
                            stats.host_memory_trims += 1
                    continue

                is_large = spec.nbytes > large_tensor_trim_bytes
                if dev_stage is None or dev_stage.numel() < spec.nbytes:
                    dev_view = None
                    dev_stage = None
                    dev_stage = torch.empty((spec.nbytes,), dtype=torch.uint8, device=bcast_ctx.device)
                dev_view = dev_stage[: spec.nbytes]
                dist.broadcast(dev_view, src=bcast_ctx.src_global_rank, group=bcast_ctx.group)
                stats.bcast_tensors += 1
                stats.bcast_bytes += spec.nbytes

                recv_buf: bytearray | None = recv_pool.acquire(spec.nbytes)
                try:
                    dst_u8 = torch.frombuffer(recv_buf, dtype=torch.uint8, count=spec.nbytes)
                    dst_u8.copy_(dev_view, non_blocking=False)
                    dev_view = None
                    if is_large:
                        dev_stage = None
                        _release_device_cache(bcast_ctx.device)
                    tensor = dst_u8.view(spec.torch_dtype).reshape(spec.shape)
                    del dst_u8
                except BaseException:
                    dev_view = None
                    recv_buf = None
                    raise

                live_host_bytes = len(recv_buf) + sum(len(b) for b in recv_pool._free_bufs)
                if live_host_bytes > stats.peak_ring_bytes:
                    stats.peak_ring_bytes = live_host_bytes
                stats.tensors_yielded += 1
                stats.bytes_read += spec.nbytes
                try:
                    yield spec.name, tensor
                finally:
                    del tensor
                    if pending_large_trim:
                        pending_large_trim = False
                        _trim_host_memory(run_gc=True)
                        stats.host_memory_trims += 1
                    if recv_buf is not None:
                        sole_owned = sys.getrefcount(recv_buf) == recv_pool._sole_rc
                        if is_large:
                            recv_buf = None
                            if sole_owned:
                                _trim_host_memory(run_gc=True)
                                stats.host_memory_trims += 1
                            else:
                                pending_large_trim = True
                        else:
                            recv_pool.recycle(recv_buf, sole_owned=sole_owned)
                            recv_buf = None
    finally:
        dev_view = None
        dev_stage = None
        recv_pool.clear()
        _release_device_cache(bcast_ctx.device)
        if pending_large_trim:
            _trim_host_memory(run_gc=True)
            stats.host_memory_trims += 1


def fast_weights_iterator(
    files: list[str],
    use_tqdm_on_load: bool,
    strategy: str | None,
    *,
    model: Any,
    source_prefix: str,
    stats_out: FastLoaderStats | None = None,
) -> Iterator[tuple[str, Any]]:
    """Wave 0/4A fast bounded async safetensors iterator with optional Rank-0 broadcast."""
    if strategy not in (None, "lazy"):
        from vllm.model_executor.model_loader.weight_utils import safetensors_weights_iterator

        yield from safetensors_weights_iterator(files, use_tqdm_on_load, strategy)
        return

    logger = _get_logger()
    ring_mb = _parse_int_env("H3_NPU_PREFETCH_RING_MB", DEFAULT_PREFETCH_RING_MB, minimum=1)
    ring_cap_bytes = ring_mb * 1024 * 1024
    large_tensor_trim_bytes = _resolve_large_tensor_trim_bytes()
    workers = _parse_int_env("H3_NPU_PREFETCH_WORKERS", DEFAULT_PREFETCH_WORKERS, minimum=1, maximum=16)

    wanted = _build_fast_wanted_policy(model, source_prefix, logger)
    dtype_map = _safetensors_dtype_map()
    ordered_files = sorted(files, key=_natural_sort_key)

    stats = stats_out if stats_out is not None else FastLoaderStats()
    stats.shards_total = len(ordered_files)

    index_map = _load_sibling_index_weight_map(ordered_files)
    candidate_files: list[str] = []
    for path in ordered_files:
        if index_map is not None:
            shard_keys = index_map.get(os.path.basename(path), [])
            if shard_keys and not any(wanted(k) for k in shard_keys):
                stats.shards_pruned_by_index += 1
                stats.tensors_skipped += len(shard_keys)
                continue
        candidate_files.append(path)

    plans: list[_ShardPlan] = []
    for path in candidate_files:
        plan, skipped = _inspect_safetensors_header(path, wanted, dtype_map)
        stats.tensors_skipped += skipped
        if not plan.fallback_safe_open and not plan.tensors:
            stats.shards_pruned_by_header += 1
            continue
        plans.append(plan)

    bcast_ctx = _resolve_bcast_group(model, source_prefix)
    use_rank0_bcast = False
    if bcast_ctx is not None:
        use_rank0_bcast = _negotiate_rank0_bcast(plans, bcast_ctx, source_prefix, logger)

    if use_rank0_bcast:
        shift = 0
    else:
        plans, shift = _stagger_shards_for_rank(plans)
    stats.stagger_shift = shift
    stats.shards_loaded = len(plans)
    bcast_role = (
        ("src" if bcast_ctx.group_rank == 0 else "dst")
        if use_rank0_bcast and bcast_ctx is not None
        else "none"
    )
    stats.rank0_bcast = use_rank0_bcast
    stats.rank0_bcast_role = bcast_role

    logger.info(
        "H3 fast bounded weight load: component=%s shards=%d/%d (pruned_index=%d pruned_header=%d) "
        "ring_mb=%d large_trim_mb=%.1f workers=%d stagger_shift=%d skip_vision=%s "
        "rank0_bcast=%d role=%s",
        source_prefix,
        len(plans),
        stats.shards_total,
        stats.shards_pruned_by_index,
        stats.shards_pruned_by_header,
        ring_mb,
        large_tensor_trim_bytes / (1024 * 1024),
        workers,
        shift,
        os.environ.get("H3_NPU_SKIP_VISION_TOWER", "0"),
        1 if use_rank0_bcast else 0,
        bcast_role,
    )

    if not plans:
        return

    prefetcher: _BoundedAsyncSafetensorsPrefetcher | None = None
    if use_rank0_bcast and bcast_ctx is not None:
        if bcast_ctx.group_rank == 0:
            prefetcher = _BoundedAsyncSafetensorsPrefetcher(
                plans,
                ring_cap_bytes=ring_cap_bytes,
                num_workers=workers,
                stats=stats,
                large_tensor_trim_bytes=large_tensor_trim_bytes,
            )
            raw_iterator: Iterator[tuple[str, Any]] = _iter_rank0_bcast_src(
                prefetcher, wanted, bcast_ctx, large_tensor_trim_bytes, stats
            )
        else:
            raw_iterator = _iter_rank0_bcast_dst(
                plans, bcast_ctx, large_tensor_trim_bytes, stats
            )
    else:
        prefetcher = _BoundedAsyncSafetensorsPrefetcher(
            plans,
            ring_cap_bytes=ring_cap_bytes,
            num_workers=workers,
            stats=stats,
            large_tensor_trim_bytes=large_tensor_trim_bytes,
        )
        raw_iterator = prefetcher.iter_tensors(wanted)

    iterator: Iterator[tuple[str, Any]] = raw_iterator
    if use_tqdm_on_load:
        try:
            from tqdm.auto import tqdm
            from vllm.model_executor.model_loader.weight_utils import _BAR_FORMAT, enable_tqdm

            total_tensors = sum(len(p.tensors) for p in plans if not p.fallback_safe_open)
            desc = (
                f"Loading safetensors checkpoint shards (H3 rank0-bcast {bcast_role})"
                if use_rank0_bcast
                else "Loading safetensors checkpoint shards (H3 fast async ring)"
            )
            iterator = tqdm(
                iterator,
                total=total_tensors or None,
                desc=desc,
                disable=not enable_tqdm(use_tqdm_on_load),
                bar_format=_BAR_FORMAT,
            )
        except ImportError:
            pass

    try:
        yield from iterator
    finally:
        close_fn = getattr(raw_iterator, "close", None)
        if callable(close_fn):
            close_fn()
        if prefetcher is not None:
            prefetcher.close()
        _trim_host_memory(run_gc=True)
        stats.host_memory_trims += 1
        logger.info(
            "H3 fast bounded weight load done: component=%s tensors=%d skipped=%d bytes=%d "
            "peak_ring_mb=%.1f alloc=%d reused=%d fadvise=%d trims=%d fallback_shards=%d "
            "rank0_bcast=%d role=%s",
            source_prefix,
            stats.tensors_yielded,
            stats.tensors_skipped,
            stats.bytes_read,
            stats.peak_ring_bytes / (1024 * 1024),
            stats.buffers_allocated,
            stats.buffers_reused,
            stats.fadvise_calls,
            stats.host_memory_trims,
            stats.shards_fallback_safe_open,
            1 if use_rank0_bcast else 0,
            bcast_role,
        )


def weights_iterator(
    files: list[str],
    use_tqdm_on_load: bool,
    strategy: str | None,
    *,
    model: Any,
    source_prefix: str,
) -> Iterator[tuple[str, Any]]:
    if os.environ.get("H3_NPU_FAST_WEIGHT_LOAD") == "1":
        yield from fast_weights_iterator(
            files,
            use_tqdm_on_load,
            strategy,
            model=model,
            source_prefix=source_prefix,
        )
        return

    from safetensors import safe_open
    from tqdm.auto import tqdm
    from vllm.logger import init_logger
    from vllm.model_executor.model_loader.weight_utils import (
        _BAR_FORMAT, _natural_sort_key, enable_tqdm, safetensors_weights_iterator,
    )

    policy = prefetch_policy(model, source_prefix)
    if strategy not in (None, "lazy") or policy is None:
        yield from safetensors_weights_iterator(files, use_tqdm_on_load, strategy)
        return
    logger = init_logger(__name__)
    logger.info(
        "H3 bounded serial pre-read: component=%s current_tensor_limit=%d buffer_per_reader=%d readers=%d; no shard lookahead",
        source_prefix, MAX_TENSOR_BYTES, READ_BLOCK_BYTES, reader_count(),
    )
    # Deliberately does not call the upstream whole-component auto-prefetch.
    # File and key order match the existing serial mmap iterator exactly.
    for path in tqdm(sorted(files, key=_natural_sort_key),
                     desc="Loading safetensors checkpoint shards (bounded tensor pre-read)",
                     disable=not enable_tqdm(use_tqdm_on_load), bar_format=_BAR_FORMAT):
        with safe_open(path, framework="pt") as handle:
            reader = CurrentTensorReader(path)
            try:
                for name in handle.keys():
                    if policy(name):
                        reader.warm(name)
                    yield name, handle.get_tensor(name)
            finally:
                reader.close()
                logger.info(
                    "H3 bounded serial pre-read file=%s tensors=%d bytes=%d large_skipped=%d hint_failed=%s",
                    os.path.basename(path), reader.tensors_read, reader.bytes_read,
                    reader.large_skipped, reader.failed,
                )
