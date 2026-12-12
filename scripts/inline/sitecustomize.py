"""Keep multimodal payloads on SGLang's inline transport in this server only."""

import errno
from multiprocessing import shared_memory

_original = shared_memory.SharedMemory.__init__


def _inline(self, name=None, create=False, size=0, **kwargs):
    if create:
        raise OSError(errno.EOPNOTSUPP, "use inline transport for multimodal payloads")
    return _original(self, name=name, create=create, size=size, **kwargs)


shared_memory.SharedMemory.__init__ = _inline
