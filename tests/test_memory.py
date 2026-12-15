"""Platform behaviour of the memory-hint module.

The reported Windows failure was: ``find_library("c")`` returns ``None`` and
``ctypes.CDLL(None)`` raises ``TypeError: argument of type 'NoneType' is not
iterable`` — a traceback that ended a run before the first model was fitted. These
tests pin the platform gate, the swallowed ctypes errors, and the guarantee that
``release_memory()`` can never raise.
"""

from __future__ import annotations

import types

import pytest

from delayed_feedback_fraud import _memory


# --------------------------------------------------------------------------- #
# which CDLL handles are attempted
# --------------------------------------------------------------------------- #


def test_linux_tries_glibc_names_then_the_process_image(monkeypatch) -> None:
    monkeypatch.setattr(_memory.sys, "platform", "linux")
    monkeypatch.setattr(_memory.ctypes.util, "find_library", lambda _name: None)
    assert _memory._candidate_handles() == ("libc.so.6", "libc.so", None)


def test_linux_keeps_the_find_library_result(monkeypatch) -> None:
    monkeypatch.setattr(_memory.sys, "platform", "linux")
    monkeypatch.setattr(_memory.ctypes.util, "find_library", lambda _name: "libc.so.9")
    assert "libc.so.9" in _memory._candidate_handles()


def test_linux_does_not_repeat_a_name(monkeypatch) -> None:
    monkeypatch.setattr(_memory.sys, "platform", "linux")
    monkeypatch.setattr(_memory.ctypes.util, "find_library", lambda _name: "libc.so.6")
    handles = _memory._candidate_handles()
    assert handles.count("libc.so.6") == 1


@pytest.mark.parametrize("platform", ["win32", "cygwin", "msys", "aix", "freebsd13", "emscripten"])
def test_no_handle_is_attempted_off_posix(monkeypatch, platform: str) -> None:
    monkeypatch.setattr(_memory.sys, "platform", platform)
    assert _memory._candidate_handles() == ()


def test_windows_never_reaches_find_library(monkeypatch) -> None:
    """Windows has no malloc_trim, so the lookup must not even be attempted."""

    def explode(_name: str) -> str:  # pragma: no cover - must not run
        raise AssertionError("find_library must not be called on Windows")

    monkeypatch.setattr(_memory.sys, "platform", "win32")
    monkeypatch.setattr(_memory.ctypes.util, "find_library", explode)
    assert _memory._candidate_handles() == ()


def test_darwin_uses_the_process_image(monkeypatch) -> None:
    monkeypatch.setattr(_memory.sys, "platform", "darwin")
    assert _memory._candidate_handles() == (None,)


# --------------------------------------------------------------------------- #
# what happens when a candidate fails
# --------------------------------------------------------------------------- #


def test_malloc_trim_is_false_when_nothing_is_attempted(monkeypatch) -> None:
    monkeypatch.setattr(_memory, "_candidate_handles", lambda: ())

    def explode(*_args, **_kwargs):  # pragma: no cover - must not run
        raise AssertionError("ctypes.CDLL must not be called when there is no candidate")

    monkeypatch.setattr(_memory.ctypes, "CDLL", explode)
    assert _memory._malloc_trim() is False


def test_malloc_trim_swallows_the_windows_type_error(monkeypatch) -> None:
    """The exact Windows shape: no candidate loads and CDLL(None) raises TypeError."""
    monkeypatch.setattr(_memory, "_candidate_handles", lambda: (None,))

    def windows_like_cdll(name=None):
        if name in (None, ""):
            # ctypes/__init__.py on Windows: `if '/' in name or '\\' in name`
            raise TypeError("argument of type 'NoneType' is not iterable")
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(_memory.ctypes, "CDLL", windows_like_cdll)
    assert _memory._malloc_trim() is False


def test_malloc_trim_swallows_the_reported_windows_call_chain(monkeypatch) -> None:
    """find_library("c") -> None, glibc names missing, CDLL(None) -> TypeError."""
    monkeypatch.setattr(_memory.sys, "platform", "linux")
    monkeypatch.setattr(_memory.ctypes.util, "find_library", lambda _name: None)

    def windows_like_cdll(name=None):
        if name in (None, ""):
            raise TypeError("argument of type 'NoneType' is not iterable")
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(_memory.ctypes, "CDLL", windows_like_cdll)
    assert _memory._malloc_trim() is False  # no traceback


def test_malloc_trim_moves_to_the_next_candidate(monkeypatch) -> None:
    calls: list[str | None] = []
    good = types.SimpleNamespace(malloc_trim=lambda _flags: 1)

    def cdll(name=None):
        calls.append(name)
        if name == "libc.so.6":
            raise OSError("libc.so.6: cannot open shared object file")
        if name == "libc.so":
            return types.SimpleNamespace()  # loaded, but no malloc_trim
        return good

    monkeypatch.setattr(_memory, "_candidate_handles", lambda: ("libc.so.6", "libc.so", None))
    monkeypatch.setattr(_memory.ctypes, "CDLL", cdll)
    assert _memory._malloc_trim() is True
    assert calls == ["libc.so.6", "libc.so", None]


def test_malloc_trim_reports_true_when_the_call_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(_memory, "_candidate_handles", lambda: ("libc.so.6",))
    monkeypatch.setattr(_memory.ctypes, "CDLL", lambda name=None: types.SimpleNamespace(malloc_trim=lambda f: 1))
    assert _memory._malloc_trim() is True


def test_malloc_trim_is_false_when_the_symbol_is_missing(monkeypatch) -> None:
    """macOS: the library loads, glibc's malloc_trim is not there."""
    monkeypatch.setattr(_memory, "_candidate_handles", lambda: (None,))
    monkeypatch.setattr(_memory.ctypes, "CDLL", lambda name=None: types.SimpleNamespace())
    assert _memory._malloc_trim() is False


def test_malloc_trim_is_false_when_the_call_fails(monkeypatch) -> None:
    def explode(_flags: int) -> int:
        raise OSError("malloc_trim: unexpected")

    monkeypatch.setattr(_memory, "_candidate_handles", lambda: ("libc.so.6",))
    monkeypatch.setattr(_memory.ctypes, "CDLL", lambda name=None: types.SimpleNamespace(malloc_trim=explode))
    assert _memory._malloc_trim() is False


# --------------------------------------------------------------------------- #
# release_memory() is always safe to call
# --------------------------------------------------------------------------- #


def test_release_memory_collects_garbage(monkeypatch) -> None:
    collected: list[int] = []
    monkeypatch.setattr(_memory, "gc", types.SimpleNamespace(collect=lambda: collected.append(1)))
    monkeypatch.setattr(_memory, "_malloc_trim", lambda: False)
    _memory.release_memory()
    assert collected == [1]


@pytest.mark.parametrize("error", [TypeError, OSError, AttributeError, RuntimeError])
def test_release_memory_never_raises(monkeypatch, error: type[Exception]) -> None:
    """A platform quirk in the trim call must not survive into the experiment loop."""

    def explode() -> bool:
        raise error("host quirk")

    monkeypatch.setattr(_memory, "_malloc_trim", explode)
    assert _memory.release_memory() is None


def test_release_memory_is_callable_on_this_host() -> None:
    """The real call on whatever platform runs the suite: returns a bool, never raises."""
    assert isinstance(_memory._malloc_trim(), bool)
    assert _memory.release_memory() is None


def test_callers_only_use_release_memory() -> None:
    """The loaders/pipeline must go through release_memory(), not _malloc_trim()."""
    from pathlib import Path

    for relative in ("src/delayed_feedback_fraud/pipeline.py", "src/delayed_feedback_fraud/data/loaders.py"):
        source = Path(relative).read_text(encoding="utf-8")
        assert "_malloc_trim(" not in source
        assert "release_memory()" in source
