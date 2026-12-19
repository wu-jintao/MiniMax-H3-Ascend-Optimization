# SPDX-License-Identifier: Apache-2.0
"""Experimental native backend. Target torch_npu2.10 smoke is mandatory.

No global runtime flags, empty_cache, new kernels, batching, or model changes.
"""
from __future__ import annotations

from threading import RLock
from contextlib import contextmanager

_CAPTURE_LOCK = RLock()


@contextmanager
def capture_native_format(sdk, device):
    # Pinned torch_npu config has a setter only. Read the actual C option.
    with _CAPTURE_LOCK:
        previous = sdk._C._npu_getOption('ALLOW_INTERNAL_FORMAT')
        if previous not in (b'enable', b'disable'):
            raise RuntimeError('Cannot read original ALLOW_INTERNAL_FORMAT: '+repr(previous))
        sdk.npu.synchronize(device)
        sdk.npu.config.allow_internal_format = False
        try:
            yield
        finally:
            try:
                sdk.npu.synchronize(device)
            finally:
                sdk.npu.config.allow_internal_format = previous == b'enable'


def storage_bytes(shape, stride, element_bytes):
    if len(shape) != len(stride) or any(size <= 0 for size in shape):
        return None
    active = sorted((step, size) for size, step in zip(shape, stride) if size > 1)
    span = 1
    for step, size in active:
        if step < span:
            return None  # Reject overlapping/zero/negative active strides.
        span += (size - 1) * step
    return span * element_bytes


def ncdhw_parent_shape(shape, stride):
    """Admit only a standard NCDHW spatial crop, preserving its base format."""
    if len(shape) != 5 or len(stride) != 5:
        return None
    b, c, d, h, w = shape
    sb, sc, sd, sh, sw = stride
    if b != 1 or d != 1 or sw != 1 or sh < w or sc != sd or sc % sh:
        return None
    parent_h = sc // sh
    if parent_h < h or sb != c * sc:
        return None
    return (1, c, 1, parent_h, sh)


class TorchNpuTileBackend:
    static_input_cap = 64 * 1024**2
    static_output_cap = 1024**2
    allocation_increment_cap = 512 * 1024**2
    minimum_free_before_capture = 2 * 1024**3

    def __init__(self, device, channels):
        import torch
        import torch_npu
        self.torch, self.sdk, self.npu = torch, torch_npu, torch_npu.npu
        self.device = torch.device(device)
        self.channels = channels
        self.pending = None
        self.pool = self.npu.MemPool()
        self.capture_stream = self.npu.Stream(device=self.device)
        self.observations = {}
        for name in ('NPUGraph', 'Stream', 'stream', 'current_stream', 'is_current_stream_capturing', 'mem_get_info', 'memory_allocated'):
            if not hasattr(self.npu, name):
                raise RuntimeError('Required target NPU API missing: ' + name)
        if not hasattr(torch_npu, 'get_npu_format'):
            raise RuntimeError('Cannot validate target NPU input format')

    def key(self, tile):
        return (tuple(tile.shape), tuple(tile.stride()), str(tile.dtype), str(tile.device),
                self.sdk.get_npu_format(tile) if tile.device.type == 'npu' else None)

    def supports(self, tile):
        t = self.torch
        if (tile.device != self.device or tile.device.type != 'npu'
                or tuple(tile.shape) != (1, self.channels, 1, 16, 16)
                or tile.dtype != t.float32 or tile.requires_grad
                or t.is_grad_enabled() or not t.is_autocast_enabled('npu')
                or t.get_autocast_dtype('npu') != t.bfloat16
                or self.npu.is_current_stream_capturing()
                or self.sdk.get_npu_format(tile) not in (2, 30)):
            return False
        size = storage_bytes(tuple(tile.shape), tuple(tile.stride()), tile.element_size())
        if self.sdk.get_npu_format(tile) == 30:
            parent = ncdhw_parent_shape(tuple(tile.shape), tuple(tile.stride()))
            if parent is None:
                return False
            size = self.channels * parent[-2] * parent[-1] * tile.element_size()
        return size is not None and size <= self.static_input_cap

    def capture(self, fn, tile):
        t, npu = self.torch, self.npu
        if self.pending is not None:
            raise RuntimeError('Unclosed native tile graph resources')
        free, _ = npu.mem_get_info(self.device)
        if free < self.minimum_free_before_capture:
            raise RuntimeError('Insufficient measured HBM headroom before capture')
        state = {'stream': self.capture_stream, 'graph': npu.NPUGraph(),
                 'input': None, 'output': None, 'begun': False, 'capture_attempted': False}
        self.pending = state  # Keep references even if capture fails.
        allocated_before = npu.memory_allocated(self.device)
        producer = npu.current_stream(self.device)
        state['stream'].wait_stream(producer)
        with capture_native_format(self.sdk, self.device), npu.stream(state['stream']), t.inference_mode(), t.autocast('npu', dtype=t.bfloat16):
            # Preserve physical strides; clone() would make a sliced tile dense.
            if self.sdk.get_npu_format(tile) == 30:
                parent_shape = ncdhw_parent_shape(tuple(tile.shape), tuple(tile.stride()))
                if parent_shape is None:
                    raise RuntimeError('Unsupported NCDHW parent stride')
                parent = t.empty(parent_shape, dtype=tile.dtype, device=tile.device)
                state['input'] = parent[..., :tile.shape[-2], :tile.shape[-1]]
                del parent  # input view retains the whole storage.
            else:
                state['input'] = t.empty_strided(tuple(tile.shape), tuple(tile.stride()), dtype=tile.dtype, device=tile.device)
            if tuple(state['input'].stride()) != tuple(tile.stride()) or self.sdk.get_npu_format(state['input']) != self.sdk.get_npu_format(tile):
                raise RuntimeError('Static input did not preserve the admitted original layout')
            state['input'].copy_(tile)
            tile.record_stream(state['stream'])
            for _ in range(3):
                warm = fn(state['input'])
            if tuple(warm.shape) != (1, 3, 1, 256, 256) or warm.dtype not in (t.bfloat16, t.float32):
                raise RuntimeError('Native tile output is outside this graph contract')
            state['output_dtype'] = warm.dtype
            del warm
        state['stream'].synchronize()
        with _CAPTURE_LOCK, capture_native_format(self.sdk, self.device), npu.stream(state['stream']), t.inference_mode(), t.autocast('npu', dtype=t.bfloat16):
            # A failing capture_begin may already have changed runtime state.
            state['capture_attempted'] = True
            state['begun'] = True
            state['graph'].capture_begin(pool=self.pool.id)  # Default global mode; no empty_cache.
            try:
                state['output'] = fn(state['input'])
            except BaseException:
                try:
                    state['graph'].capture_end()
                    state['begun'] = False
                except BaseException:
                    pass  # Preserve pending state; owner must restart if unsafe.
                raise
            else:
                state['graph'].capture_end()
                state['begun'] = False
        state['stream'].synchronize()
        if state['output'].dtype != state['output_dtype']:
            raise RuntimeError('Captured output dtype differs from native warmup')
        input_bytes = state['input'].untyped_storage().nbytes()
        output_bytes = state['output'].numel() * state['output'].element_size()
        allocated_delta = npu.memory_allocated(self.device) - allocated_before
        self.observations.update(static_input_storage_bytes=input_bytes, static_output_bytes=output_bytes,
                                 allocated_increment_after_capture_bytes=allocated_delta,
                                 measured_free_before_capture_bytes=free)
        if input_bytes > self.static_input_cap or output_bytes > self.static_output_cap or allocated_delta > self.allocation_increment_cap:
            raise RuntimeError('Observed graph allocation exceeded admission budget')
        return state

    def run(self, state, tile):
        t, npu = self.torch, self.npu
        consumer = npu.current_stream(self.device)
        state['stream'].wait_stream(consumer)
        with npu.stream(state['stream']), t.inference_mode(), t.autocast('npu', dtype=t.bfloat16):
            state['input'].copy_(tile)  # Required on every replay and every tile.
            tile.record_stream(state['stream'])
            state['graph'].replay()
            output = state['output'].clone()  # Never return static output views.
            output.record_stream(consumer)
        consumer.wait_stream(state['stream'])
        return output

    def finish(self, state):
        state['stream'].synchronize()

    def drain_and_dispose(self, entry):
        state = self.pending
        if state is None:
            return
        if state['begun']:
            raise RuntimeError('Capture may still be active; retain buffers and restart worker')
        state['stream'].synchronize()
        state['graph'].reset()
        state['input'] = state['output'] = state['graph'] = None
        self.pending = None
