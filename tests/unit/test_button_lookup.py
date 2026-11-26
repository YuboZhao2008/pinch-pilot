"""Exercise the lookup worker without loading a native Windows provider."""

import ctypes
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic, sleep
from unittest.mock import Mock

import pytest

from pinch_pilot import button_lookup
from pinch_pilot.button_lookup import ButtonLookup, Rect


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> Mock:
    user32 = Mock()
    user32.GetForegroundWindow.return_value = 7
    user32.WindowFromPhysicalPoint.return_value = 8
    user32.GetAncestor.return_value = 7

    @contextmanager
    def automation() -> Iterator[tuple[ctypes.c_void_p, ctypes.c_void_p]]:
        try:
            yield ctypes.c_void_p(1), ctypes.c_void_p(2)
        finally:
            user32.automation_closed()

    monkeypatch.setattr(button_lookup, "_load_user32", lambda: user32)
    monkeypatch.setattr(button_lookup, "_display_size", lambda user: (1920, 1200))
    monkeypatch.setattr(button_lookup, "_automation", automation)
    return user32


def _await_rectangles(lookup: ButtonLookup, x: int, y: int) -> tuple[Rect, ...]:
    deadline = monotonic() + 1
    while monotonic() < deadline:
        rectangles = lookup.query(x, y)
        if rectangles:
            return rectangles
        sleep(0.005)
    raise AssertionError("Lookup did not publish its probe result.")


def test_nearby_lookup_stays_nonblocking_while_native_probe_waits(
    monkeypatch: pytest.MonkeyPatch, native: Mock
) -> None:
    entered = threading.Event()
    resume = threading.Event()

    def read_hit(
        automation: ctypes.c_void_p, walker: ctypes.c_void_p, point: tuple[int, int]
    ) -> Rect | None:
        assert threading.current_thread() is not threading.main_thread()
        entered.set()
        assert resume.wait(1)
        return (106, 92, 124, 112) if point[0] >= 106 else None

    monkeypatch.setattr(button_lookup, "_hit", read_hit)
    lookup = ButtonLookup()
    try:
        assert lookup.size == (1920, 1200)
        assert lookup.query(100, 100) == ()
        assert entered.wait(1)
        assert not resume.is_set()
        assert lookup.query(100, 100) == ()
        resume.set()
        assert _await_rectangles(lookup, 100, 100) == ((106, 92, 124, 112),)
        assert lookup.query(101, 100) == ((106, 92, 124, 112),)
        assert lookup.query(80, 100) == ()
    finally:
        resume.set()
        lookup.close()
    assert not lookup._worker.is_alive()
    native.automation_closed.assert_called_once()
    assert lookup.query(100, 100) == ()


def test_focus_and_cache_age_invalidate_results(
    monkeypatch: pytest.MonkeyPatch, native: Mock
) -> None:
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(button_lookup, "monotonic", clock)
    rectangle = (92, 92, 119, 119)
    monkeypatch.setattr(button_lookup, "_hit", lambda *args: rectangle)
    lookup = ButtonLookup()
    try:
        assert _await_rectangles(lookup, 100, 100) == (rectangle,)
        native.GetForegroundWindow.return_value = 15
        assert lookup.query(100, 100) == ()
        native.GetForegroundWindow.return_value = 7
        # A switch away and back invalidates earlier data even for the same HWND.
        assert lookup.query(100, 100) == ()
        assert _await_rectangles(lookup, 100, 100) == (rectangle,)
        clock.return_value = 10.23
        assert lookup.query(100, 100) == ()
        assert _await_rectangles(lookup, 100, 100) == (rectangle,)
    finally:
        lookup.close()


def test_probe_filters_large_malformed_and_wrong_window_rectangles(
    monkeypatch: pytest.MonkeyPatch, native: Mock
) -> None:
    native.WindowFromPhysicalPoint.side_effect = lambda point: 18 if point.x >= 106 else 8
    native.GetAncestor.side_effect = lambda handle, flag: {8: 7, 18: 17}[handle]

    def read_hit(
        automation: ctypes.c_void_p, walker: ctypes.c_void_p, point: tuple[int, int]
    ) -> Rect | None:
        x, y = point
        assert x < 106
        if (x, y) == (100, 100):
            return (5, 85, 196, 118)  # Too wide.
        if (x, y) == (91, 100):
            return (96, 90, 95, 110)  # Invalid.
        if (x, y) == (100, 109):
            return (90, 100, 122, 115)  # Center is in another window.
        if (x, y) == (100, 91):
            return (92, 85, 102, 95)
        return None

    monkeypatch.setattr(button_lookup, "_hit", read_hit)
    lookup = ButtonLookup()
    try:
        assert _await_rectangles(lookup, 100, 100) == ((92, 85, 102, 95),)
    finally:
        lookup.close()


@pytest.mark.parametrize("direct_hit", [False, True])
def test_budget_limited_probe_leaves_target_unchanged(
    monkeypatch: pytest.MonkeyPatch, native: Mock, direct_hit: bool
) -> None:
    clock = Mock(side_effect=(10.0, 10.01, 10.09))
    monkeypatch.setattr(button_lookup, "monotonic", clock)
    rectangle = (95 if direct_hit else 106, 92, 124, 112)
    monkeypatch.setattr(
        button_lookup,
        "_hit",
        lambda automation, walker, point: rectangle if point[0] >= rectangle[0] else None,
    )
    lookup = ButtonLookup()
    try:
        request = button_lookup._Request((100, 100), 7, 0, 10.0)
        result = lookup._probe(ctypes.c_void_p(1), ctypes.c_void_p(2), request, 10.08)
        assert result == ()
    finally:
        lookup.close()
