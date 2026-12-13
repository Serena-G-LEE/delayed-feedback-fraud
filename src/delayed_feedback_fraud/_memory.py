"""Return freed memory to the operating system after big allocations.

numpy/pandas release large buffers with ``free()``, but glibc keeps freed heap
blocks in per-thread arenas. A run that streams a 6.4 M-row file and then trains
dozens of boosters therefore grows its *virtual* data segment monotonically even
though resident memory stays flat, and on a machine with a data-segment limit the
next ordinary allocation fails with an opaque MemoryError.

``malloc_trim(0)`` is the glibc call that releases those blocks. It is a no-op
(guarded) on platforms without it, so this module is safe to import everywhere.
"""

from __future__ import annotations

import ctypes
import gc


def _malloc_trim() -> bool:
    for name in ("libc.so.6", "libc.so", None):  # None = the main program (macOS)
        try:
            libc = ctypes.CDLL(name) if name else ctypes.CDLL(None)
            return bool(libc.malloc_trim(0))
        except (OSError, AttributeError):
            continue
    return False


def release_memory() -> None:
    """Collect garbage and hand free heap blocks back to the OS (best effort)."""
    gc.collect()
    _malloc_trim()
