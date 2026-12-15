"""Return freed memory to the operating system after big allocations.

numpy/pandas release large buffers with ``free()``, but glibc keeps freed heap
blocks in per-thread arenas. A run that streams a 6.4 M-row file and then trains
dozens of boosters therefore grows its *virtual* data segment monotonically even
though resident memory stays flat, and on a machine with a data-segment limit the
next ordinary allocation fails with an opaque MemoryError.

``malloc_trim(0)`` is the glibc call that releases those blocks. It exists only in
glibc, so it is attempted only where it can exist (Linux, and the process image on
macOS) and skipped everywhere else: on Windows there is no ``malloc_trim``,
``find_library("c")`` returns ``None`` and ``ctypes.CDLL(None)`` raises
``TypeError`` instead of returning a handle. Importing and calling this module is
therefore safe on every platform, and the call is a guarded no-op when the symbol
is missing.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import gc
import sys

# glibc names in the order worth trying. ``None`` means "the running process's own
# image", which is how the symbol is reached on macOS.
_GLIBC_NAMES = ("libc.so.6", "libc.so")


def _candidate_handles() -> tuple[str | None, ...]:
    """``ctypes.CDLL`` arguments to try on this platform; empty means "don't try".

    ``malloc_trim`` is a glibc extension, so only Linux (and macOS via the process
    image, where the lookup simply fails) is worth attempting. Restricting the list
    here is what keeps Windows out of ``ctypes``: there ``CDLL(None)`` does not mean
    the process image and raises ``TypeError``.
    """
    if sys.platform.startswith("linux"):
        names: list[str | None] = list(_GLIBC_NAMES)
        found = ctypes.util.find_library("c")
        if found and found not in names:
            names.append(found)
        names.append(None)
        return tuple(names)
    if sys.platform == "darwin":
        return (None,)
    return ()


def _malloc_trim() -> bool:
    """Best-effort ``malloc_trim(0)``. True only when the call actually ran."""
    for candidate in _candidate_handles():
        try:
            libc = ctypes.CDLL(candidate) if candidate else ctypes.CDLL(None)
        except (OSError, TypeError, AttributeError):
            # OSError: the library is not there. TypeError/AttributeError: this
            # platform's ctypes does not accept the handle (Windows with None).
            continue
        try:
            return bool(libc.malloc_trim(0))
        except (AttributeError, OSError, TypeError):
            # The library loaded but has no malloc_trim (macOS, musl) or the call
            # itself failed: try the next candidate, then give up quietly.
            continue
    return False


def release_memory() -> None:
    """Collect garbage and hand free heap blocks back to the OS (best effort)."""
    gc.collect()
    try:
        _malloc_trim()
    except Exception:  # pragma: no cover - tidying memory must never fail a run
        # Defensive only: _malloc_trim already swallows what it can raise. A host
        # quirk must not turn a memory hint into an experiment-ending traceback.
        pass
