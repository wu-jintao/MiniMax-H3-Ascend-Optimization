# SPDX-License-Identifier: Apache-2.0
"""Experimental decode-local integration. Imported only for opted-in NPU."""
from contextlib import contextmanager
import logging
from threading import Lock, get_ident

logger = logging.getLogger(__name__)
_CREATION_LOCK = Lock()
_BACKENDS_ATTRIBUTE = '_h3_npu_tile_graph_backend_slots'


def _backend_slot(vae, backend_type):
    key = (vae.device.type, vae.device.index)
    with _CREATION_LOCK:
        slots = getattr(vae, _BACKENDS_ATTRIBUTE, None)
        if slots is None:
            slots = {}
            setattr(vae, _BACKENDS_ATTRIBUTE, slots)
        slot = slots.get(key)
        if slot is None:
            slot = {'backend': backend_type(vae.device, vae.latent_channels),
                    'lock': Lock(), 'thread': None, 'failed': False}
            slots[key] = slot
        return slot


@contextmanager
def tile_graph_scope(vae):
    # Lazy: no torch_npu import for CPU/CUDA or the default-off path.
    from torch.nn.modules import module as module_hooks
    from ..image_vae import MiniMaxH3ImageVAE
    from .session import RequestTileGraph
    from .backend import TorchNpuTileBackend

    def signature():
        return tuple((root_name + '.' + name, id(value), value.data_ptr(),
                      tuple(value.shape), str(value.dtype), str(value.device))
                     for root_name, root in [('conv', vae.post_quant_conv), ('decoder', vae.decoder)]
                     for name, value in list(root.named_parameters()) + list(root.named_buffers()))

    slot = _backend_slot(vae, TorchNpuTileBackend)
    if slot['thread'] == get_ident():
        raise RuntimeError('Reentrant VAE tile graph decode is unsupported')
    with slot['lock']:
        slot['thread'] = get_ident()
        session = None
        backend = slot['backend']
        try:
            if slot['failed'] or backend.pending is not None:
                raise SystemExit('NPU VAE tile backend has unsafe pending state; restart worker')
            expected = signature()

            def guard():
                return (not (module_hooks._global_forward_pre_hooks or module_hooks._global_forward_hooks)
                        and not any(m._forward_pre_hooks or m._forward_hooks or m.training
                                    for root in (vae.post_quant_conv, vae.decoder) for m in root.modules())
                        and getattr(vae._decode_tile, '__func__', None) is MiniMaxH3ImageVAE._decode_tile
                        and signature() == expected)

            # Same backend owns the final owner's persistent pool/stream.
            # Graph/input/output and conditioning remain per-decode only.
            session = RequestTileGraph(lambda: vae._decode_tile, backend, enabled=True, guard=guard)
            try:
                with session:
                    yield session  # Has .map; synchronize one local subset.
            except BaseException as error:
                if session.metrics.get('graph_failures', 0) or session.close_error is not None:
                    slot['failed'] = True
                    logger.exception('H3 NPU VAE native graph failure: %r; observations=%s', error, backend.observations)
                    raise SystemExit('NPU VAE tile graph failed; worker restart required') from error
                raise
        finally:
            slot['thread'] = None
            if session is not None:
                logger.info('H3 NPU VAE tile graph decode: metrics=%s backend=%s close_error=%s',
                            dict(session.metrics), backend.observations, session.close_error)
