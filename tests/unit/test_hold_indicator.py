"""Test desktop overlay state and placement without opening a real window."""

import ctypes
from typing import Any
from unittest.mock import Mock

import pytest

from pinch_pilot import hold_indicator
from pinch_pilot.hold_indicator import HoldIndicator, _MonitorInfo, _Point, _Rect


def test_scroll_feedback_changes_level_and_returns_to_hold_ring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32, gdi32 = Mock(), Mock()
    install = Mock()
    cursor = _Point(480, 95)

    def read_cursor(target: Any) -> int:
        ctypes.memmove(target, ctypes.byref(cursor), ctypes.sizeof(cursor))
        return 1

    def read_monitor(_monitor: int, target: Any) -> int:
        info = _MonitorInfo(ctypes.sizeof(_MonitorInfo), _Rect(0, 100, 500, 400))
        ctypes.memmove(target, ctypes.byref(info), ctypes.sizeof(info))
        return 1

    user32.CreateWindowExW.return_value = 1
    user32.GetCursorPos.side_effect = read_cursor
    user32.GetMonitorInfoW.side_effect = read_monitor
    monkeypatch.setattr(hold_indicator, "_load_apis", lambda: (user32, gdi32))
    monkeypatch.setattr(hold_indicator, "_install_pixels", install)

    indicator = HoldIndicator()
    indicator.show_scroll(0)
    indicator.show_scroll(0)
    indicator.show_scroll(3)
    indicator.show_scroll(-2)
    assert user32.SetWindowPos.call_count == 1
    assert user32.SetWindowPos.call_args.args[2:4] == (424, 100)

    indicator.show(False)
    user32.ShowWindow.assert_called_once_with(1, 0)
    indicator.show(True)
    assert user32.SetWindowPos.call_args.args[2:4] == (458, 73)
    pixels = [call.args[3] for call in install.call_args_list]
    assert len(set(pixels[:-1])) == 4
    assert pixels[-1] == pixels[0]

    indicator.close()
    indicator.close()
    user32.DestroyWindow.assert_called_once_with(1)
