# SPDX-License-Identifier: Apache-2.0
"""Decode-scoped, one-entry graph lifecycle; disabled unless opted in.

Backend owns device capture/streams. This module never imports torch_npu.
"""
from __future__ import annotations

from collections import Counter
from threading import Lock


class RequestTileGraph:
    """One serialized graph session per VAE decode, never shared across prompts.

    fn_getter resolves the current native tile callback for eager fallbacks.
    No module state may change during a map call.
    """

    def __init__(self, fn_getter, backend=None, *, enabled=False, guard=lambda: True):
        self.fn_getter, self.backend, self.enabled, self.guard = fn_getter, backend, enabled, guard
        self._lock = Lock()
        self._entry = self._key = self._fn_key = None
        self._closed = self._broken = self._disabled = False
        self.metrics = Counter()
        self.close_error = None

    @staticmethod
    def _identity(fn):
        return (id(fn.__self__), id(fn.__func__)) if hasattr(fn, '__self__') and hasattr(fn, '__func__') else id(fn)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            self.close()
        except BaseException as error:
            self.close_error = repr(error)
            if value is None:
                raise
            if hasattr(value, 'add_note'):
                value.add_note('Tile graph cleanup also failed: ' + repr(error))
        return False

    def __call__(self, tile):
        return self.map([tile])[0]

    def _retire_locked(self):
        if self.backend is not None:
            self.backend.drain_and_dispose(self._entry)
        self._entry = self._key = self._fn_key = None

    def map(self, tiles):
        with self._lock:
            if self._closed or self._broken:
                raise RuntimeError('Tile graph session closed or failed; do not reuse it')
            if not tiles:
                return []
            fn = self.fn_getter()
            if not self.enabled or self.backend is None or self._disabled:
                self.metrics['eager_tiles'] += len(tiles)
                return [fn(tile) for tile in tiles]
            try:
                allowed = bool(self.guard())
            except RuntimeError:
                allowed = False
            fn_key = self._identity(fn)
            if not allowed or (self._fn_key is not None and self._fn_key != fn_key):
                self._retire_locked()
                self._disabled = True
                self.metrics['guard_bypass_maps'] += 1
                self.metrics['eager_tiles'] += len(tiles)
                return [fn(tile) for tile in tiles]
            keys = [self.backend.key(tile) for tile in tiles]
            if (any(not self.backend.supports(tile) for tile in tiles)
                    or any(key != keys[0] for key in keys)
                    or (self._key is not None and keys[0] != self._key)):
                # Never recapture a different shape/stride in this decode.
                self.metrics['shape_or_contract_bypass_maps'] += 1
                self.metrics['eager_tiles'] += len(tiles)
                return [fn(tile) for tile in tiles]
            try:
                if self._entry is None:
                    self._entry = self.backend.capture(fn, tiles[0])
                    self._key, self._fn_key = keys[0], fn_key
                    self.metrics['captures'] += 1
                outputs = []
                for tile in tiles:
                    # copy -> replay -> independent clone, even for first tile.
                    outputs.append(self.backend.run(self._entry, tile))
                    self.metrics['replays'] += 1
                # Complete clone copies before unlocking or disposal/reuse.
                self.backend.finish(self._entry)
                return outputs
            except BaseException:
                self._broken = True
                self.metrics['graph_failures'] += 1
                raise  # Hardware failures are not silent eager fallbacks.

    def close(self):
        with self._lock:
            if self._closed:
                return
            try:
                self._retire_locked()
            except BaseException:
                self._broken = True
                raise  # Retain backend's pending buffers if drain is unsafe.
            self._closed = True
            self.metrics['closed'] = 1
