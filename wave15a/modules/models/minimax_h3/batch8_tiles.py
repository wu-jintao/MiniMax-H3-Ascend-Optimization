"""Default-off native VAE batch8 map; no decoder change, Graph or feature cache."""
from __future__ import annotations
from collections import Counter
import os

FLAG = "H3_NPU_VAE_COMPONENT_BATCH8"


class TorchOps:
    """Loaded only by explicit B8; source dtype/math are never converted."""
    def __init__(self):
        import torch
        import torch_npu
        self.torch, self.sdk = torch, torch_npu

    def spec(self, tile):
        return (tuple(tile.shape), str(tile.dtype), str(tile.device),
                self.sdk.get_npu_format(tile) if tile.device.type == "npu" else None)

    def concatenate(self, tiles):
        packed = self.torch.cat(tiles, dim=0)
        original_format = self.sdk.get_npu_format(tiles[0])
        if self.sdk.get_npu_format(packed) != original_format:
            packed = self.sdk.npu_format_cast(packed, original_format)
        return packed

    def clone(self, tensor):
        return tensor.clone()

    def finish(self, tile):
        if tile.device.type == "npu":
            self.sdk.npu.current_stream(tile.device).synchronize()


class Batch8TileMap:
    """One map per decode/local subset. No persistent input/output tensor slots.

    Native fn stays unmodified. Do NOT place this below the existing B1 graph
    scope or replace vae._decode_tile: choose one strategy at the map callsite.
    """
    def __init__(self, native_fn, *, enabled=None, ops=None, require_npu=True):
        self.native_fn = native_fn
        self.enabled = os.environ.get(FLAG, "0") == "1" if enabled is None else bool(enabled)
        self.ops = ops
        self.require_npu = require_npu
        self.metrics = Counter()
        self.batch_sizes = []
        self._active = False
        self._failed = False

    def __call__(self, tile):
        # Individual callbacks cannot magically batch; record a visible bypass.
        self.metrics["individual_callback_bypass"] += 1
        return self.native_fn(tile)

    def _admit(self, tile):
        spec = self.ops.spec(tile)
        shape, dtype, device, format_id = spec
        if shape != (1, 24, 1, 16, 16):
            return False, spec, "shape_boundary"
        if dtype not in ("torch.float32", "float32"):
            return False, spec, "input_dtype"
        if self.require_npu and not device.startswith("npu"):
            return False, spec, "device"
        if self.require_npu and format_id not in (2, 30):
            return False, spec, "format"
        return True, spec, None

    def map(self, tiles):
        if self._active or self._failed:
            raise RuntimeError("Reentrant or failed VAE batch map cannot be reused")
        self.metrics = Counter(input_tiles=len(tiles))
        self.batch_sizes = []
        if not tiles:
            return []
        if not self.enabled:
            self.metrics["native_b1_calls"] = len(tiles)
            self.metrics["output_tiles"] = len(tiles)
            return [self.native_fn(tile) for tile in tiles]
        if self.ops is None:
            self.ops = TorchOps()
        self._active = True
        outputs, pending = [], []
        signature = None

        def flush():
            nonlocal signature
            if not pending:
                return
            count = len(pending)
            packed = self.ops.concatenate(pending)  # Allocation/copy/format included in map wall.
            packed_shape, packed_dtype, packed_device, packed_format = self.ops.spec(packed)
            if (packed_shape != (count, 24, 1, 16, 16) or packed_dtype != signature[1]
                    or packed_device != signature[2] or packed_format != signature[3]):
                raise RuntimeError("Batch concatenate changed shape/dtype/device/format")
            self.metrics["native_batch_calls"] += 1
            self.batch_sizes.append(count)  # Last5/4 use nativeB5/B4; no padding/extra work.
            decoded = self.native_fn(packed)  # All original24layers execute; exactly once.
            shape, _, _, _ = self.ops.spec(decoded)
            if shape != (count, 3, 1, 256, 256):
                raise RuntimeError("Native decoder output batch/geometry mismatch")
            for index in range(count):
                outputs.append(self.ops.clone(decoded[index:index + 1]))
                self.metrics["independent_output_clones"] += 1
            self.metrics["stacked_tiles"] += count
            pending.clear()
            signature = None

        try:
            for tile in tiles:
                admitted, spec, reason = self._admit(tile)
                if not admitted:
                    flush()
                    self.metrics["native_b1_boundary_calls"] += 1
                    self.metrics["bypass_" + reason] += 1
                    outputs.append(self.ops.clone(self.native_fn(tile)))
                    continue
                if pending and spec != signature:
                    flush()
                if not pending:
                    signature = spec
                pending.append(tile)
                if len(pending) == 8:
                    flush()
            flush()
            self.ops.finish(tiles[0])  # Complete all copies/clones once per local subset.
            self.metrics["finish_calls"] += 1
            self.metrics["output_tiles"] = len(outputs)
            if len(outputs) != len(tiles):
                raise RuntimeError("Lost/reordered tile outputs")
            return outputs
        except BaseException:
            self.metrics["failed_maps"] += 1
            self._failed = True
            raise  # No eager retry after native/kernel/stack failure.
        finally:
            pending.clear()
            self._active = False

    def report(self):
        return {"enabled": self.enabled, "metrics": dict(self.metrics),
                "effective_batch_sizes": list(self.batch_sizes), "graph": False,
                "scope": "Native batch along B only; originalfn/weights/math intact, but BF16 kernel selection may change bits. No TP/blend or feature/prompt/output cache."}
