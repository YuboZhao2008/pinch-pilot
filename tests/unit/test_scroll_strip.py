"""Run the hover strip state machine with a fake desktop and native renderer."""

import ctypes
from unittest.mock import Mock

import pytest

from pinch_pilot import scroll_strip
from pinch_pilot.hold_indicator import _Point
from pinch_pilot.scroll_strip import ScrollStrip


@pytest.mark.parametrize("exit_by", ["sideways", "lost", "gap", "replacement", "mouse_moved"])
def test_strip_docks_captures_drives_and_exits(
    monkeypatch: pytest.MonkeyPatch, exit_by: str
) -> None:
    user32, gdi32 = Mock(), Mock()
    install = Mock()
    monkeypatch.setattr(scroll_strip, "_load_scroll_api", lambda: (user32, gdi32))
    monkeypatch.setattr(scroll_strip, "_install_pixels", install)
    user32.GetSystemMetrics.side_effect = (1001, 801)
    user32.WindowFromPoint.return_value = 12
    user32.GetAncestor.return_value = 13
    user32.GetForegroundWindow.return_value = 13
    native_cursor = _Point(250, 240)

    def read_cursor(target: ctypes.c_void_p) -> int:
        ctypes.memmove(target, ctypes.byref(native_cursor), ctypes.sizeof(native_cursor))
        return 1

    user32.GetCursorPos.side_effect = read_cursor
    strip = ScrollStrip()
    for index in range(7):
        state = strip.update((0.25, 0.3, False), index / 10, "hand", button_held=False)
        assert not state.captured and not state.wheel
    user32.SetWindowPos.assert_called_once()
    assert user32.SetWindowPos.call_args.args[2:4] == (290, 143)

    state = strip.update((0.33, 0.3, True), 0.7, "hand", button_held=False)
    assert state.captured and state.park == (0.25, 0.3) and state.wheel == 0
    for index in range(8, 12):
        state = strip.update((0.33, 0.3, False), index / 10, "hand", button_held=False)
        assert state.captured and state.wheel == 0 and state.park is None
    assert state.status.startswith("Scroll paused")

    quiet_up = (0.33, 214 / 800, False)
    up_entry = strip.update(quiet_up, 1.2, "hand", button_held=False)
    assert up_entry.captured and up_entry.wheel == 0
    assert strip.update(quiet_up, 1.29, "hand", button_held=False).wheel == 0
    assert strip.update(quiet_up, 1.30, "hand", button_held=False).wheel == 120
    assert strip.update(quiet_up, 1.40, "hand", button_held=False).wheel == 0

    # Brief opposite motion brakes first. It must not scroll before the reversal dwell.
    down = (0.33, 0.45, False)
    assert strip.update(down, 1.45, "hand", button_held=False).wheel == 0
    assert strip.update(quiet_up, 1.49, "hand", button_held=False).wheel == 0
    assert strip.update(down, 1.53, "hand", button_held=False).wheel == 0
    assert strip.update(down, 1.63, "hand", button_held=False).wheel == -120
    assert strip.update(down, 1.74, "hand", button_held=False).wheel == -120
    assert strip.update((0.33, 0.3, False), 1.85, "hand", button_held=False).wheel == 0

    now = 1.95
    pointer = None if exit_by == "lost" else (0.05 if exit_by == "sideways" else 0.33, 0.18, False)
    if exit_by == "mouse_moved":
        native_cursor.x = 80
    state = strip.update(
        pointer,
        now + (0.2 if exit_by == "gap" else 0),
        "different" if exit_by == "replacement" else "hand",
        button_held=False,
    )
    assert state.captured and state.restore == (0.25, 0.3) and not state.wheel
    assert not strip.captured
    user32.ShowWindow.assert_called_once()
    strip.close()
    user32.DestroyWindow.assert_called_once()
