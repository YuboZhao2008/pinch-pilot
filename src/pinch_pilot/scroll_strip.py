"""Native, click-through scroll strip with virtual hover and a parked pointer."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .hold_indicator import (
    _HWND_TOPMOST,
    _SW_HIDE,
    _SWP_NOACTIVATE,
    _SWP_NOSIZE,
    _SWP_SHOWWINDOW,
    _WS_EX_LAYERED,
    _WS_EX_NOACTIVATE,
    _WS_EX_TOOLWINDOW,
    _WS_EX_TOPMOST,
    _WS_EX_TRANSPARENT,
    _WS_POPUP,
    _install_pixels,
    _load_apis,
    _Point,
)

_WIDTH = 78
_HEIGHT = 194
_MIDDLE = _HEIGHT // 2
_GAP = 40
_STEADY_PX = 12
_DOCK_S = 0.40
_HOVER_S = 0.33
_CENTER_BAND = 23
_SIDE_SLOP = 8
_FRAME_GAP_S = 0.18
_WHEEL_DETENT = 120
_DIRECTION_DWELL_S = 0.10
_REARM_S = 0.30
_GA_ROOT = 2
_SPI_GETMOUSEWHEELROUTING = 0x201C
_MOUSEWHEEL_ROUTING_MOUSE_POS = 2


@dataclass(frozen=True, slots=True)
class ScrollAction:
    """Suppress normal output when captured, park once, and reseed on exit."""

    captured: bool = False
    park: tuple[float, float] | None = None
    restore: tuple[float, float] | None = None
    wheel: int = 0
    status: str = ""


@dataclass(frozen=True, slots=True)
class _Dock:
    pixel: tuple[int, int]
    aim: tuple[float, float]
    target: int
    left: int
    top: int


def _load_scroll_api() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    user32, gdi32 = _load_apis()
    handle, integer, uint = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    user32.GetSystemMetrics.argtypes = (integer,)
    user32.GetSystemMetrics.restype = integer
    user32.WindowFromPoint.argtypes = (_Point,)
    user32.WindowFromPoint.restype = handle
    user32.GetForegroundWindow.argtypes = ()
    user32.GetForegroundWindow.restype = handle
    user32.GetAncestor.argtypes = (handle, uint)
    user32.GetAncestor.restype = handle
    user32.SystemParametersInfoW.argtypes = (uint, uint, handle, uint)
    user32.SystemParametersInfoW.restype = integer
    return user32, gdi32


@lru_cache(maxsize=20)
def _strip_pixels(level: int | None, progress: int, marker: int | None) -> bytes:
    pixels = np.zeros((_HEIGHT, _WIDTH, 4), dtype=np.uint8)
    white = (247, 248, 243, 255)
    muted = (196, 181, 172, 255)
    accent = (187, 244, 67, 255)
    cv2.rectangle(pixels, (1, 1), (_WIDTH - 2, _HEIGHT - 2), white, -1)
    cv2.rectangle(pixels, (2, 2), (_WIDTH - 3, _HEIGHT - 3), (29, 23, 18, 255), -1)

    def label(text: str, y: int, color: tuple[int, int, int, int], scale: float) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, _), _ = cv2.getTextSize(text, font, scale, 1)
        cv2.putText(pixels, text, ((_WIDTH - width) // 2, y), font, scale, color, 1, cv2.LINE_AA)

    label("SCROLL", 23, white, 0.47)
    mid = _WIDTH // 2
    for sign in (1, -1):
        for index in range(3):
            y = _MIDDLE - sign * (27 + 10 * index)
            color = accent if level is not None and sign * level > index else muted
            for side in (-1, 1):
                cv2.line(pixels, (mid, y - 4 * sign), (mid + side * 8, y + 3 * sign), color, 2)
    cv2.rectangle(pixels, (5, _MIDDLE - 15), (_WIDTH - 6, _MIDDLE + 15), (62, 54, 43, 255), -1)
    text = "PAUSE" if level is not None else "HOLD" if progress else "HOVER"
    label(text, _MIDDLE + 3, accent if level == 0 or progress else white, 0.43)
    if progress:
        cv2.line(pixels, (10, _MIDDLE + 10), (10 + 7 * progress, _MIDDLE + 10), accent, 2)
    label("SIDE EXIT", 183, muted, 0.35)
    if marker is not None:
        cv2.rectangle(
            pixels, (_WIDTH - 10, marker - 4), (_WIDTH - 3, marker + 4), (20, 16, 13, 255), -1
        )
        cv2.rectangle(pixels, (_WIDTH - 9, marker - 3), (_WIDTH - 4, marker + 3), accent, -1)
    return pixels.tobytes()


class ScrollStrip:
    """Dock beside steady aim, then capture the virtual pointer on hover."""

    def __init__(self) -> None:
        self._user32, self._gdi32 = _load_scroll_api()
        width = self._user32.GetSystemMetrics(0)
        height = self._user32.GetSystemMetrics(1)
        if width <= _WIDTH or height <= _HEIGHT:
            raise OSError("Could not obtain primary monitor bounds for the scroll strip.")
        self._width, self._height = int(width), int(height)
        self._dock: _Dock | None = None
        self._steady: tuple[int, int, float] | None = None
        self._captured = False
        self._engaged = False
        self._hover_s: float | None = None
        self._last_s: float | None = None
        self._hand_id: str | None = None
        self._partial_wheel = 0.0
        self._direction = 0
        self._direction_since_s = 0.0
        self._driving = False
        self._rearm_s = 0.0
        self._appearance: tuple[int | None, int, int | None] | None = None
        self._shown = False
        styles = (
            _WS_EX_TOPMOST
            | _WS_EX_TRANSPARENT
            | _WS_EX_TOOLWINDOW
            | _WS_EX_LAYERED
            | _WS_EX_NOACTIVATE
        )
        window = self._user32.CreateWindowExW(
            styles,
            "Static",
            "Pinch Pilot - Scroll Strip",
            _WS_POPUP,
            0,
            0,
            _WIDTH,
            _HEIGHT,
            None,
            None,
            None,
            None,
        )
        if not window:
            raise OSError("Could not create the desktop scroll strip.")
        self._window: int | None = window

    @property
    def captured(self) -> bool:
        return self._captured

    def update(
        self,
        pointer: tuple[float, float, bool] | None,
        timestamp_s: float,
        hand_id: str | None,
        *,
        button_held: bool,
    ) -> ScrollAction:
        """Return the effects for one processed camera frame."""
        dt = 0.0 if self._last_s is None else timestamp_s - self._last_s
        interrupted = self._hand_id != hand_id or not 0 <= dt <= _FRAME_GAP_S
        self._last_s, self._hand_id = timestamp_s, hand_id
        if interrupted or hand_id is None or pointer is None or button_held:
            return self._exit(timestamp_s)

        x, y = self._pixel(*pointer[:2])
        if not self._captured and self._dock is None:
            if not pointer[2] and timestamp_s >= self._rearm_s:
                self._settle(x, y, pointer[:2], timestamp_s)
            return ScrollAction(status="Hover the strip to scroll" if self._shown else "")

        dock = self._dock
        assert dock is not None
        inside = dock.left <= x < dock.left + _WIDTH
        offset = y - (dock.top + _MIDDLE)
        if not self._captured:
            if inside and 0 <= y - dock.top < _HEIGHT:
                if self._target_at(dock.pixel) != dock.target:
                    self._exit(timestamp_s)
                    # Suppress a click aimed at the now invalid strip.
                    return ScrollAction(captured=True, restore=dock.aim)
                self._captured = True
                self._hover_s = timestamp_s if abs(offset) <= _CENTER_BAND else None
                self._paint(dock, None, int(self._hover_s is not None), offset)
                return ScrollAction(captured=True, park=dock.aim, status="Hover center to start")
            low, high = sorted((dock.pixel[0], dock.left + _WIDTH // 2))
            if pointer[2] or not (low - 34 <= x <= high + 34 and abs(offset) < _HEIGHT):
                self._exit(timestamp_s)
                return ScrollAction()
            return ScrollAction(status="Hover the strip to scroll")

        if not dock.left - _SIDE_SLOP <= x < dock.left + _WIDTH + _SIDE_SLOP:
            return self._exit(timestamp_s)
        if not self._parked_over_target(dock):
            return self._exit(timestamp_s)
        if not self._engaged:
            return self._hover(dock, offset, timestamp_s)
        return self._drive(dock, offset, timestamp_s, dt)

    def _pixel(self, x: float, y: float) -> tuple[int, int]:
        return round(x * (self._width - 1)), round(y * (self._height - 1))

    def _settle(self, x: int, y: int, aim: tuple[float, float], timestamp_s: float) -> None:
        if (
            self._steady is None
            or max(abs(x - self._steady[0]), abs(y - self._steady[1])) > _STEADY_PX
        ):
            self._steady = x, y, timestamp_s
            return
        if timestamp_s - self._steady[2] < _DOCK_S:
            return
        target = self._target_at((x, y))
        if target is None:
            return
        left = x + _GAP
        if left + _WIDTH > self._width:
            left = max(0, x - _GAP - _WIDTH)
        top = min(max(0, y - _MIDDLE), self._height - _HEIGHT)
        self._dock = _Dock((x, y), aim, target, left, top)
        self._paint(self._dock, None, 0)

    def _target_at(self, point: tuple[int, int]) -> int | None:
        window = self._user32.WindowFromPoint(_Point(*point))
        if not window or window == self._window:
            return None
        root = self._user32.GetAncestor(window, _GA_ROOT) or window
        if root != self._user32.GetForegroundWindow():
            routing = ctypes.c_uint32()
            if (
                not self._user32.SystemParametersInfoW(
                    _SPI_GETMOUSEWHEELROUTING, 0, ctypes.byref(routing), 0
                )
                or routing.value != _MOUSEWHEEL_ROUTING_MOUSE_POS
            ):
                return None
        return int(window)

    def _parked_over_target(self, dock: _Dock) -> bool:
        cursor = _Point()
        return bool(
            self._user32.GetCursorPos(ctypes.byref(cursor))
            and max(abs(cursor.x - dock.pixel[0]), abs(cursor.y - dock.pixel[1])) <= 3
            and self._target_at((cursor.x, cursor.y)) == dock.target
        )

    def _hover(self, dock: _Dock, offset: int, timestamp_s: float) -> ScrollAction:
        if abs(offset) > _CENTER_BAND:
            self._hover_s = None
        elif self._hover_s is None:
            self._hover_s = timestamp_s
        elapsed = 0.0 if self._hover_s is None else timestamp_s - self._hover_s
        if elapsed >= _HOVER_S:
            self._engaged = True
            self._paint(dock, 0, 0, offset)
            return ScrollAction(captured=True, status="Scroll paused | Move sideways to leave")
        self._paint(dock, None, round(8 * elapsed / _HOVER_S), offset)
        return ScrollAction(captured=True, status="Hover center to start")

    def _drive(self, dock: _Dock, offset: int, timestamp_s: float, dt: float) -> ScrollAction:
        distance = min(1.0, max(0.0, (abs(offset) - _CENTER_BAND) / (_MIDDLE - _CENTER_BAND)))
        if not distance:
            self._brake()
            self._paint(dock, 0, 0, offset)
            return ScrollAction(captured=True, status="Scroll paused | Move sideways to leave")
        direction = -1 if offset > 0 else 1
        level = direction * (1 + int(distance > 0.33) + int(distance > 0.67))
        name = "up" if direction > 0 else "down"
        self._paint(dock, level, 0, offset)
        if direction != self._direction:
            self._brake()
            self._direction = direction
            self._direction_since_s = timestamp_s
        if not self._driving:
            if timestamp_s - self._direction_since_s < _DIRECTION_DWELL_S - 1e-9:
                return ScrollAction(captured=True, status=f"Hover to scroll {name}")
            self._driving = True
            # A deliberate zone entry gives immediate feedback, even at the lowest rate.
            detents = direction
        else:
            self._partial_wheel += direction * dt * (1.0 + 10.0 * distance)
            detents = int(self._partial_wheel)
            self._partial_wheel -= detents
        return ScrollAction(
            captured=True, wheel=detents * _WHEEL_DETENT, status=f"Scrolling {name}"
        )

    def _brake(self) -> None:
        self._direction = 0
        self._driving = False
        self._partial_wheel = 0.0

    def _paint(
        self, dock: _Dock, level: int | None, progress: int, offset: int | None = None
    ) -> None:
        window = self._window
        assert window is not None
        marker = (
            None if offset is None else min(_HEIGHT - 8, max(8, _MIDDLE + 3 * round(offset / 3)))
        )
        appearance = level, progress, marker
        if appearance != self._appearance:
            _install_pixels(
                window,
                self._user32,
                self._gdi32,
                _strip_pixels(*appearance),
                width=_WIDTH,
                height=_HEIGHT,
            )
            self._appearance = appearance
        if not self._shown:
            flags = _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_SHOWWINDOW
            if not self._user32.SetWindowPos(
                window, _HWND_TOPMOST, dock.left, dock.top, 0, 0, flags
            ):
                raise OSError("Could not show the desktop scroll strip.")
            self._shown = True

    def _exit(self, timestamp_s: float) -> ScrollAction:
        dock = self._dock
        restore = None
        if dock is not None and self._captured:
            restore = dock.aim
            self._rearm_s = timestamp_s + _REARM_S
        if self._shown:
            self._user32.ShowWindow(self._window, _SW_HIDE)
            self._shown = False
        self._captured = self._engaged = False
        self._dock = self._steady = self._hover_s = None
        self._brake()
        return ScrollAction(captured=restore is not None, restore=restore)

    def close(self) -> None:
        if self._window is not None:
            if not self._user32.DestroyWindow(self._window):
                raise OSError("Could not close the desktop scroll strip.")
            self._window = None
