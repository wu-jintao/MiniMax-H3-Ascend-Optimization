# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configurable native batched tile decoder with optional NPUGraph capture.

Supports any batch size >= 2 (e.g. 8, 16, 32) configured via
``H3_NPU_VAE_NATIVE_BATCH`` and optional ``torch.npu.NPUGraph`` replay via
``H3_NPU_VAE_BATCH_GRAPH=1`` (at most 2 captured graphs per batch-size key:
one for the full batch ``B`` and one for a single tail remainder ``rem``).

Eliminates per-tile ``.clone()`` allocations and downstream ``torch.stack``
copies by pre-allocating a single contiguous ``local_decoded`` buffer once per
local tile subset and writing each decoded batch directly into its slice.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import logging
import os
from threading import RLock
from typing import Any, Callable

import torch

logger = logging.getLogger(__name__)

_CAPTURE_LOCK = RLock()
_DEFAULT_MIN_FREE_BYTES = 512 * 1024**2


def parse_native_batch_size(env_value: str | None, *, default: int = 8) -> int:
    """Parse ``H3_NPU_VAE_NATIVE_BATCH`` into an integer batch size."""
    if env_value is None or not env_value.strip():
        return default
    return int(env_value.strip())


@contextmanager
def _capture_native_format(sdk: Any, device: torch.device):
    """Temporarily disable Ascend internal format during NPUGraph capture.

    Mirrors ``vae_npu_tile_graph/backend.py:capture_native_format``: reads the
    actual C option when available because ``torch_npu.npu.config`` exposes a
    setter-only ``allow_internal_format`` property on pinned ``torch_npu``.
    """
    with _CAPTURE_LOCK:
        c_mod = getattr(sdk, "_C", None)
        get_opt = getattr(c_mod, "_npu_getOption", None) if c_mod is not None else None
        previous_opt = None
        if callable(get_opt):
            try:
                previous_opt = get_opt("ALLOW_INTERNAL_FORMAT")
            except Exception:
                previous_opt = None

        npu = getattr(sdk, "npu", None) or getattr(torch, "npu", None)
        if npu is not None and hasattr(npu, "synchronize"):
            npu.synchronize(device)

        cfg = getattr(npu, "config", None) if npu is not None else None
        previous_attr = getattr(cfg, "allow_internal_format", None) if cfg is not None else None
        if cfg is not None:
            cfg.allow_internal_format = False
        try:
            yield
        finally:
            try:
                if npu is not None and hasattr(npu, "synchronize"):
                    npu.synchronize(device)
            finally:
                if cfg is not None:
                    if previous_opt in (b"enable", b"disable"):
                        cfg.allow_internal_format = previous_opt == b"enable"
                    elif previous_attr is not None:
                        cfg.allow_internal_format = bool(previous_attr)


class FastBatchOps:
    """Tensor/device ops adapter for batched tile execution (NPU or CPU)."""

    def __init__(self, sdk: Any = None) -> None:
        self._sdk = sdk
        self._sdk_loaded = sdk is not None

    def _get_sdk(self) -> Any:
        if not self._sdk_loaded:
            self._sdk_loaded = True
            try:
                import torch_npu

                self._sdk = torch_npu
            except ImportError:
                self._sdk = None
        return self._sdk

    def get_format(self, tensor: torch.Tensor) -> int | None:
        if tensor.device.type != "npu":
            return None
        sdk = self._get_sdk()
        if sdk is not None and hasattr(sdk, "get_npu_format"):
            return int(sdk.get_npu_format(tensor))
        return None

    def spec(self, tile: torch.Tensor) -> tuple[tuple[int, ...], str, str, int | None]:
        return (
            tuple(tile.shape),
            str(tile.dtype),
            str(tile.device),
            self.get_format(tile),
        )

    def concatenate(self, tiles: list[torch.Tensor]) -> torch.Tensor:
        packed = torch.cat(tiles, dim=0)
        if tiles[0].device.type == "npu":
            sdk = self._get_sdk()
            if sdk is not None and hasattr(sdk, "get_npu_format") and hasattr(sdk, "npu_format_cast"):
                original_format = sdk.get_npu_format(tiles[0])
                if sdk.get_npu_format(packed) != original_format:
                    packed = sdk.npu_format_cast(packed, original_format)
        return packed

    def finish(self, tensor: torch.Tensor) -> None:
        if tensor.device.type != "npu":
            return
        sdk = self._get_sdk()
        npu = getattr(sdk, "npu", None) if sdk is not None else getattr(torch, "npu", None)
        if npu is not None and hasattr(npu, "current_stream"):
            npu.current_stream(tensor.device).synchronize()


@dataclass
class _CapturedBatchGraph:
    graph: Any
    static_in: torch.Tensor
    static_out: torch.Tensor
    stream: Any
    batch_count: int
    output_shape: tuple[int, ...]
    output_dtype: torch.dtype


class NPUBatchGraphPool:
    """Persistent NPUGraph cache bounded to at most 2 graphs per batch-size key.

    Per batch-size key ``(configured_batch_size, tile_tail_shape, dtype, device,
    format)``, reserves:
      - slot ``"full"`` for ``count == configured_batch_size``
      - slot ``"tail"`` for the first observed ``count != configured_batch_size``

    Any additional distinct count under the same key runs eagerly without
    capturing a 3rd graph. Capture failures automatically fall back to eager
    batched execution without crashing the decode.
    """

    max_graphs_per_batch_key = 2
    max_batch_keys = 4
    warmup_iters = 2

    def __init__(
        self,
        *,
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        sdk: Any = None,
        min_free_bytes: int = _DEFAULT_MIN_FREE_BYTES,
    ) -> None:
        self.autocast_dtype = autocast_dtype
        self._sdk = sdk
        self._sdk_loaded = sdk is not None
        self.min_free_bytes = min_free_bytes
        self._entries: dict[tuple[Any, ...], dict[str, _CapturedBatchGraph]] = {}
        self._failed_keys: set[tuple[Any, ...]] = set()
        self._disabled = False
        self._streams: dict[str, Any] = {}
        self._pools: dict[str, Any] = {}

    def _get_sdk(self) -> Any:
        if not self._sdk_loaded:
            self._sdk_loaded = True
            try:
                import torch_npu

                self._sdk = torch_npu
            except ImportError:
                self._sdk = None
        return self._sdk

    def _get_npu(self) -> Any:
        sdk = self._get_sdk()
        npu = getattr(sdk, "npu", None) if sdk is not None else None
        return npu if npu is not None else getattr(torch, "npu", None)

    def _can_capture(self, device: torch.device) -> bool:
        if self._disabled:
            return False
        if os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
            return False
        npu = self._get_npu()
        if npu is None:
            return False
        for name in ("NPUGraph", "Stream", "stream", "current_stream"):
            if not hasattr(npu, name):
                return False
        is_capturing = getattr(npu, "is_current_stream_capturing", None)
        if callable(is_capturing):
            try:
                if is_capturing():
                    return False
            except Exception:
                return False
        return True

    def _device_resources(self, npu: Any, device: torch.device) -> tuple[Any, Any]:
        dev_key = str(device)
        stream = self._streams.get(dev_key)
        if stream is None:
            stream = npu.Stream(device=device)
            self._streams[dev_key] = stream
        pool_id = self._pools.get(dev_key)
        if pool_id is None and dev_key not in self._pools:
            if hasattr(npu, "MemPool"):
                mem_pool = npu.MemPool()
                pool_id = mem_pool.id
                # Retain MemPool object alongside its id via hidden key.
                self._pools[dev_key + ":obj"] = mem_pool
            elif hasattr(npu, "graph_pool_handle"):
                pool_id = npu.graph_pool_handle()
            else:
                pool_id = None
            self._pools[dev_key] = pool_id
        return stream, pool_id

    @staticmethod
    def _autocast_ctx(device: torch.device, dtype: torch.dtype | None):
        if dtype is not None and device.type in ("npu", "cuda", "cpu"):
            return torch.autocast(device_type=device.type, dtype=dtype)
        return nullcontext()

    def _evict_if_needed(self) -> None:
        while len(self._entries) >= self.max_batch_keys:
            oldest_key = next(iter(self._entries))
            old_slots = self._entries.pop(oldest_key)
            self._dispose_slots(old_slots)

    @staticmethod
    def _dispose_slots(slots: dict[str, _CapturedBatchGraph]) -> None:
        for entry in slots.values():
            try:
                if hasattr(entry.stream, "synchronize"):
                    entry.stream.synchronize()
                if hasattr(entry.graph, "reset"):
                    entry.graph.reset()
            except Exception:
                pass

    def reset(self) -> None:
        """Release all captured NPUGraphs and static buffers."""
        for slots in self._entries.values():
            self._dispose_slots(slots)
        self._entries.clear()
        self._failed_keys.clear()
        self._disabled = False

    def total_graphs(self) -> int:
        return sum(len(slots) for slots in self._entries.values())

    def graphs_for_key(self, batch_key: tuple[Any, ...]) -> int:
        return len(self._entries.get(batch_key, ()))

    def execute_into(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        packed: torch.Tensor,
        *,
        batch_key: tuple[Any, ...],
        configured_batch_size: int,
        get_dst_slice: Callable[[tuple[int, ...], torch.dtype, torch.device], torch.Tensor],
        metrics: Counter,
    ) -> Any | None:
        """Execute ``fn(packed)`` via NPUGraph if eligible, writing into ``get_dst_slice``.

        Returns the NPU stream that must be waited on by the consumer stream, or
        ``None`` if execution ran eagerly on the current stream.
        """
        count = int(packed.shape[0])
        slot_name = "full" if count == configured_batch_size else "tail"
        slots = self._entries.get(batch_key)
        entry = slots.get(slot_name) if slots is not None else None

        # Fast replay path when this exact batch count is already captured.
        if entry is not None and entry.batch_count == count:
            return self._replay_into(entry, packed, get_dst_slice, metrics)

        # If a different tail count already occupies the tail slot (cap = 2 graphs
        # per batch-size key), run this uncommon remainder eagerly without capture.
        if entry is not None and entry.batch_count != count:
            self._run_eager_into(fn, packed, get_dst_slice, metrics)
            return None

        if batch_key in self._failed_keys or not self._can_capture(packed.device):
            self._run_eager_into(fn, packed, get_dst_slice, metrics)
            return None

        # Enforce hard cap of 2 graphs per batch-size key.
        if slots is not None and len(slots) >= self.max_graphs_per_batch_key:
            self._run_eager_into(fn, packed, get_dst_slice, metrics)
            return None

        try:
            entry = self._capture(fn, packed)
        except Exception as exc:
            logger.warning(
                "H3 NPU VAE batch NPUGraph capture failed for key=%s count=%d (%r); "
                "falling back to eager batched decode.",
                batch_key,
                count,
                exc,
            )
            self._failed_keys.add(batch_key)
            metrics["graph_fallbacks"] += 1
            self._run_eager_into(fn, packed, get_dst_slice, metrics)
            return None

        if slots is None:
            self._evict_if_needed()
            slots = self._entries[batch_key] = {}
        slots[slot_name] = entry
        metrics["graph_captures"] += 1

        try:
            return self._replay_into(entry, packed, get_dst_slice, metrics)
        except Exception as exc:
            logger.warning(
                "H3 NPU VAE batch NPUGraph first replay failed for key=%s count=%d (%r); "
                "evicting graph and falling back to eager batched decode.",
                batch_key,
                count,
                exc,
            )
            slots.pop(slot_name, None)
            self._dispose_slots({slot_name: entry})
            self._failed_keys.add(batch_key)
            metrics["graph_fallbacks"] += 1
            self._run_eager_into(fn, packed, get_dst_slice, metrics)
            return None

    def _capture(self, fn: Callable[[torch.Tensor], torch.Tensor], packed: torch.Tensor) -> _CapturedBatchGraph:
        sdk = self._get_sdk()
        npu = self._get_npu()
        device = packed.device

        if hasattr(npu, "mem_get_info"):
            free_bytes, _ = npu.mem_get_info(device)
            if free_bytes < self.min_free_bytes:
                raise RuntimeError(
                    f"Insufficient NPU free memory for VAE batch graph capture: "
                    f"{free_bytes} < {self.min_free_bytes}"
                )

        capture_stream, pool_id = self._device_resources(npu, device)
        producer = npu.current_stream(device)
        capture_stream.wait_stream(producer)

        with (
            _capture_native_format(sdk, device),
            npu.stream(capture_stream),
            torch.inference_mode(),
            self._autocast_ctx(device, self.autocast_dtype),
        ):
            static_in = packed.detach().clone()
            if packed.device.type in ("npu", "cuda") and hasattr(packed, "record_stream"):
                packed.record_stream(capture_stream)
            warm = None
            for _ in range(self.warmup_iters):
                warm = fn(static_in)
            if warm is None or warm.shape[0] != packed.shape[0]:
                raise RuntimeError("Unexpected VAE batched warmup output shape")
            expected_shape = tuple(warm.shape)
            expected_dtype = warm.dtype
            del warm
            capture_stream.synchronize()

            graph = npu.NPUGraph()
            capture_kwargs = {"pool": pool_id} if pool_id is not None else {}
            graph.capture_begin(**capture_kwargs)
            try:
                static_out = fn(static_in)
            except BaseException:
                try:
                    graph.capture_end()
                except BaseException:
                    self._disabled = True
                raise
            else:
                graph.capture_end()
            capture_stream.synchronize()

        if tuple(static_out.shape) != expected_shape or static_out.dtype != expected_dtype:
            try:
                if hasattr(graph, "reset"):
                    graph.reset()
            except Exception:
                pass
            raise RuntimeError("Captured VAE batch graph output signature differs from warmup")

        return _CapturedBatchGraph(
            graph=graph,
            static_in=static_in,
            static_out=static_out,
            stream=capture_stream,
            batch_count=int(packed.shape[0]),
            output_shape=expected_shape,
            output_dtype=expected_dtype,
        )

    def _replay_into(
        self,
        entry: _CapturedBatchGraph,
        packed: torch.Tensor,
        get_dst_slice: Callable[[tuple[int, ...], torch.dtype, torch.device], torch.Tensor],
        metrics: Counter,
    ) -> Any:
        npu = self._get_npu()
        device = packed.device
        dst_slice = get_dst_slice(entry.output_shape[1:], entry.output_dtype, entry.static_out.device)
        consumer = npu.current_stream(device)
        entry.stream.wait_stream(consumer)
        with (
            npu.stream(entry.stream),
            torch.inference_mode(),
            self._autocast_ctx(device, self.autocast_dtype),
        ):
            entry.static_in.copy_(packed)
            if packed.device.type in ("npu", "cuda") and hasattr(packed, "record_stream"):
                packed.record_stream(entry.stream)
            entry.graph.replay()
            dst_slice.copy_(entry.static_out)
            if dst_slice.device.type in ("npu", "cuda") and hasattr(dst_slice, "record_stream"):
                dst_slice.record_stream(entry.stream)
        metrics["graph_replays"] += 1
        return entry.stream

    @staticmethod
    def _run_eager_into(
        fn: Callable[[torch.Tensor], torch.Tensor],
        packed: torch.Tensor,
        get_dst_slice: Callable[[tuple[int, ...], torch.dtype, torch.device], torch.Tensor],
        metrics: Counter,
    ) -> None:
        decoded = fn(packed)
        if decoded.shape[0] != packed.shape[0]:
            raise RuntimeError("Native decoder output batch size mismatch")
        dst_slice = get_dst_slice(tuple(decoded.shape[1:]), decoded.dtype, decoded.device)
        dst_slice.copy_(decoded)
        metrics["eager_batch_calls"] += 1


class FastBatchTileMap:
    """Configurable batch-B tile decoder with zero per-tile clones and optional NPUGraph.

    Pre-allocates a single contiguous ``local_decoded`` buffer of shape
    ``(total_slots, 1, *single_tile_out_tail)`` and writes every decoded batch
    directly into ``local_decoded[offset : offset + count, 0]``.
    """

    def __init__(
        self,
        native_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        batch_size: int = 8,
        use_graph: bool = False,
        graph_pool: NPUBatchGraphPool | None = None,
        autocast_dtype: torch.dtype = torch.bfloat16,
        ops: FastBatchOps | None = None,
        require_npu: bool = True,
    ) -> None:
        if int(batch_size) < 2:
            raise ValueError(f"FastBatchTileMap requires batch_size >= 2, got {batch_size}")
        self.native_fn = native_fn
        self.batch_size = int(batch_size)
        self.use_graph = bool(use_graph)
        self.graph_pool = graph_pool if graph_pool is not None else (
            NPUBatchGraphPool(autocast_dtype=autocast_dtype) if self.use_graph else None
        )
        self.autocast_dtype = autocast_dtype
        self.ops = ops if ops is not None else FastBatchOps()
        self.require_npu = bool(require_npu)
        self.metrics: Counter = Counter()
        self.batch_sizes: list[int] = []
        self._active = False

    def __call__(self, tile: torch.Tensor) -> torch.Tensor:
        self.metrics["individual_callback_bypass"] += 1
        return self.native_fn(tile)

    def _admit(self, tile: torch.Tensor) -> tuple[bool, tuple[Any, ...], str | None]:
        spec = self.ops.spec(tile)
        shape, _dtype, device, format_id = spec
        if len(shape) != 5 or shape[0] != 1:
            return False, spec, "shape_boundary"
        if self.require_npu and not device.startswith("npu"):
            return False, spec, "device"
        if self.require_npu and format_id is not None and format_id not in (2, 30):
            return False, spec, "format"
        return True, spec, None

    def map_contiguous(
        self,
        tiles: list[torch.Tensor],
        *,
        total_slots: int | None = None,
    ) -> torch.Tensor:
        """Decode ``tiles`` into a single contiguous ``[slots, 1, *tile_out_tail]`` buffer."""
        if self._active:
            raise RuntimeError("Reentrant FastBatchTileMap call is unsupported")
        num_tiles = len(tiles)
        if num_tiles == 0:
            raise ValueError("map_contiguous requires at least one tile")

        slots = num_tiles if total_slots is None else max(int(total_slots), num_tiles)
        self.metrics = Counter(input_tiles=num_tiles, independent_output_clones=0)
        self.batch_sizes = []
        self._active = True

        local_decoded: torch.Tensor | None = None
        pending: list[torch.Tensor] = []
        signature: tuple[Any, ...] | None = None
        write_offset = 0
        touched_streams: list[Any] = []

        def ensure_buffer(
            tile_out_shape: tuple[int, ...],
            out_dtype: torch.dtype,
            out_device: torch.device,
        ) -> torch.Tensor:
            nonlocal local_decoded
            if local_decoded is None:
                local_decoded = torch.empty(
                    (slots, *tile_out_shape),
                    dtype=out_dtype,
                    device=out_device,
                )
                if slots > num_tiles:
                    local_decoded[num_tiles:].zero_()
            elif tuple(local_decoded.shape[1:]) != tuple(tile_out_shape) or local_decoded.dtype != out_dtype:
                raise ValueError("MiniMax H3 image VAE tiles must share one output shape and dtype")
            return local_decoded

        def flush() -> None:
            nonlocal signature, write_offset
            if not pending:
                return
            count = len(pending)
            start = write_offset
            end = start + count
            packed = self.ops.concatenate(pending)
            self.metrics["native_batch_calls"] += 1
            self.batch_sizes.append(count)

            def get_dst_slice(
                out_tail_shape: tuple[int, ...],
                out_dtype: torch.dtype,
                out_device: torch.device,
            ) -> torch.Tensor:
                buf = ensure_buffer((1, *out_tail_shape), out_dtype, out_device)
                return buf[start:end, 0]

            if self.use_graph and self.graph_pool is not None:
                assert signature is not None
                batch_key = (
                    self.batch_size,
                    signature[0][1:],
                    signature[1],
                    signature[2],
                    signature[3],
                )
                stream = self.graph_pool.execute_into(
                    self.native_fn,
                    packed,
                    batch_key=batch_key,
                    configured_batch_size=self.batch_size,
                    get_dst_slice=get_dst_slice,
                    metrics=self.metrics,
                )
                if stream is not None and stream not in touched_streams:
                    touched_streams.append(stream)
            else:
                decoded = self.native_fn(packed)
                if decoded.shape[0] != count:
                    raise RuntimeError("Native decoder output batch size mismatch")
                dst_slice = get_dst_slice(tuple(decoded.shape[1:]), decoded.dtype, decoded.device)
                dst_slice.copy_(decoded)
                self.metrics["eager_batch_calls"] += 1

            self.metrics["stacked_tiles"] += count
            write_offset = end
            pending.clear()
            signature = None

        try:
            for tile in tiles:
                admitted, spec, reason = self._admit(tile)
                if not admitted:
                    flush()
                    self.metrics["native_b1_boundary_calls"] += 1
                    self.metrics["bypass_" + str(reason)] += 1
                    out = self.native_fn(tile)
                    buf = ensure_buffer(tuple(out.shape), out.dtype, out.device)
                    buf[write_offset].copy_(out)
                    write_offset += 1
                    continue
                if pending and spec != signature:
                    flush()
                if not pending:
                    signature = spec
                pending.append(tile)
                if len(pending) == self.batch_size:
                    flush()
            flush()

            if touched_streams and self.graph_pool is not None:
                npu = self.graph_pool._get_npu()
                if npu is not None and hasattr(npu, "current_stream"):
                    consumer = npu.current_stream(tiles[0].device)
                    for stream in touched_streams:
                        consumer.wait_stream(stream)
            self.metrics["output_tiles"] = write_offset
            if write_offset != num_tiles or local_decoded is None:
                raise RuntimeError("Lost/reordered tile outputs in FastBatchTileMap")
            return local_decoded
        finally:
            pending.clear()
            self._active = False

    def map(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        """Decode ``tiles`` and return zero-clone slice views from one contiguous buffer."""
        if not tiles:
            self.metrics = Counter(input_tiles=0, independent_output_clones=0, output_tiles=0)
            self.batch_sizes = []
            return []
        buf = self.map_contiguous(tiles)
        return [buf[index] for index in range(len(tiles))]

    def report(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "batch_size": self.batch_size,
            "graph": self.use_graph,
            "captured_graphs": self.graph_pool.total_graphs() if self.graph_pool is not None else 0,
            "metrics": dict(self.metrics),
            "effective_batch_sizes": list(self.batch_sizes),
        }


__all__ = [
    "FastBatchOps",
    "FastBatchTileMap",
    "NPUBatchGraphPool",
    "parse_native_batch_size",
]
