"""Read nearby small control bounds from Windows UI Automation off the frame thread."""

import ctypes
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic
from typing import Any
from uuid import UUID

type Rect = tuple[int, int, int, int]
type Pixel = tuple[int, int]

_RADIUS = 13
_REUSE_RADIUS = 5
_REFRESH_S = 0.085
_EXPIRE_S = 0.22
_PROBE_BUDGET_S = 0.15
# Nine hit tests cover the aim assist's nine-pixel margin, including diagonal approaches.
_PROBE_OFFSETS = ((0, 0), (9, 0), (-9, 0), (0, 9), (0, -9), (7, 7), (7, -7), (-7, 7), (-7, -7))
_UIA_CONTROL_TYPES = frozenset(
    (
        50000,  # Button
        50002,  # Check box
        50005,  # Hyperlink
        50011,  # Menu item
        50013,  # Radio button
        50019,  # Tab item
        50031,  # Split button
    )
)

# Slots in the Windows SDK UIAutomationClient.idl interfaces, including IUnknown.
_RELEASE = 2
_ELEMENT_FROM_POINT = 7
_RAW_VIEW_WALKER = 16
_PUT_AUTO_SET_FOCUS = 59
_PUT_CONNECTION_TIMEOUT = 61
_PUT_TRANSACTION_TIMEOUT = 63
_PARENT_ELEMENT = 3
_CURRENT_CONTROL_TYPE = 21
_CURRENT_IS_ENABLED = 28
_CURRENT_IS_OFFSCREEN = 38
_CURRENT_BOUNDING_RECTANGLE = 43

_CUIAUTOMATION8 = UUID("e22ad333-b25f-460c-83d0-0581107395c9")
_IUIAUTOMATION2 = UUID("34723aff-0c9d-49d0-9896-7ab52df8cd8a")


class _Point(ctypes.Structure):
    _fields_ = (("x", ctypes.c_int32), ("y", ctypes.c_int32))


class _Rect(ctypes.Structure):
    _fields_ = (
        ("left", ctypes.c_int32),
        ("top", ctypes.c_int32),
        ("right", ctypes.c_int32),
        ("bottom", ctypes.c_int32),
    )


class _MonitorInfo(ctypes.Structure):
    _fields_ = (
        ("size", ctypes.c_uint32),
        ("monitor", _Rect),
        ("work", _Rect),
        ("flags", ctypes.c_uint32),
        ("device", ctypes.c_wchar * 32),
    )


class _DisplayMode(ctypes.Structure):
    # DEVMODEW, with unused areas kept as groups of their native widths.
    _fields_ = (
        ("device", ctypes.c_wchar * 32),
        ("spec_version", ctypes.c_uint16),
        ("driver_version", ctypes.c_uint16),
        ("size", ctypes.c_uint16),
        ("driver_extra", ctypes.c_uint16),
        ("fields", ctypes.c_uint32),
        ("display_or_printer", ctypes.c_uint32 * 4),
        ("printer_settings", ctypes.c_uint16 * 5),
        ("form_name", ctypes.c_wchar * 32),
        ("log_pixels", ctypes.c_uint16),
        ("bits_per_pixel", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("other_display_settings", ctypes.c_uint32 * 10),
    )


def _load_user32() -> ctypes.CDLL:
    if sys.platform != "win32":
        raise OSError("Small-target lookup requires Windows.")
    user32 = ctypes.WinDLL("user32")
    handle, dword = ctypes.c_void_p, ctypes.c_uint32
    user32.GetForegroundWindow.argtypes = ()
    user32.GetForegroundWindow.restype = handle
    user32.WindowFromPhysicalPoint.argtypes = (_Point,)
    user32.WindowFromPhysicalPoint.restype = handle
    user32.GetAncestor.argtypes = (handle, dword)
    user32.GetAncestor.restype = handle
    user32.MonitorFromPoint.argtypes = (_Point, dword)
    user32.MonitorFromPoint.restype = handle
    user32.GetMonitorInfoW.argtypes = (handle, ctypes.POINTER(_MonitorInfo))
    user32.GetMonitorInfoW.restype = ctypes.c_int
    user32.EnumDisplaySettingsW.argtypes = (ctypes.c_wchar_p, dword, ctypes.POINTER(_DisplayMode))
    user32.EnumDisplaySettingsW.restype = ctypes.c_int
    return user32


def _display_size(user32: ctypes.CDLL) -> tuple[int, int]:
    info = _MonitorInfo()
    info.size = ctypes.sizeof(info)
    monitor = user32.MonitorFromPoint(_Point(0, 0), 1)  # MONITOR_DEFAULTTOPRIMARY
    if not monitor or not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise OSError("Could not find the primary display for small-target lookup.")

    mode = _DisplayMode()
    mode.size = ctypes.sizeof(mode)
    # Unlike desktop metrics in a DPI-unaware process, display modes are physical pixels.
    if not user32.EnumDisplaySettingsW(info.device, 0xFFFFFFFF, ctypes.byref(mode)):
        raise OSError("Could not read the primary display mode for small-target lookup.")
    return int(mode.width), int(mode.height)


def _call(
    instance: ctypes.c_void_p, slot: int, argtypes: tuple[type[Any], ...], *args: object
) -> int:
    if sys.platform != "win32":
        raise OSError("UI Automation requires Windows.")
    vtable = ctypes.cast(instance, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    method = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, *argtypes)(vtable[slot])
    return int(method(instance, *args))


def _release(instance: ctypes.c_void_p) -> None:
    if instance:
        _call(instance, _RELEASE, ())


@contextmanager
def _automation() -> Iterator[tuple[ctypes.c_void_p, ctypes.c_void_p]]:
    """Keep COM initialization and every interface on the worker's apartment."""
    if sys.platform != "win32":
        raise OSError("UI Automation requires Windows.")
    ole32 = ctypes.WinDLL("ole32")
    handle, dword = ctypes.c_void_p, ctypes.c_uint32
    ole32.CoInitializeEx.argtypes = (handle, dword)
    ole32.CoInitializeEx.restype = ctypes.c_int32
    ole32.CoUninitialize.argtypes = ()
    ole32.CoUninitialize.restype = None
    ole32.CoCreateInstance.argtypes = (handle, handle, dword, handle, ctypes.POINTER(handle))
    ole32.CoCreateInstance.restype = ctypes.c_int32
    if ole32.CoInitializeEx(None, 0) < 0:  # COINIT_MULTITHREADED
        raise OSError("Could not initialize UI Automation on its worker thread.")

    automation, walker = handle(), handle()
    try:
        clsid = ctypes.create_string_buffer(_CUIAUTOMATION8.bytes_le, 16)
        iid = ctypes.create_string_buffer(_IUIAUTOMATION2.bytes_le, 16)
        if (
            ole32.CoCreateInstance(clsid, None, 1, iid, ctypes.byref(automation)) < 0
            or not automation
        ):
            raise OSError("Could not create Windows UI Automation.")
        if (
            _call(automation, _PUT_AUTO_SET_FOCUS, (ctypes.c_int,), 0) < 0
            or _call(automation, _PUT_CONNECTION_TIMEOUT, (dword,), 120) < 0
            or _call(automation, _PUT_TRANSACTION_TIMEOUT, (dword,), 120) < 0
            or _call(automation, _RAW_VIEW_WALKER, (ctypes.POINTER(handle),), ctypes.byref(walker))
            < 0
        ):
            raise OSError("Could not configure Windows UI Automation.")
        yield automation, walker
    finally:
        _release(walker)
        _release(automation)
        ole32.CoUninitialize()


def _int_property(element: ctypes.c_void_p, slot: int) -> int | None:
    out = ctypes.c_int()
    if _call(element, slot, (ctypes.POINTER(ctypes.c_int),), ctypes.byref(out)) < 0:
        return None
    return out.value


def _rectangle(element: ctypes.c_void_p) -> Rect | None:
    if not _int_property(element, _CURRENT_IS_ENABLED):
        return None
    if _int_property(element, _CURRENT_IS_OFFSCREEN) != 0:
        return None
    bounds = _Rect()
    if (
        _call(element, _CURRENT_BOUNDING_RECTANGLE, (ctypes.POINTER(_Rect),), ctypes.byref(bounds))
        < 0
    ):
        return None
    return int(bounds.left), int(bounds.top), int(bounds.right), int(bounds.bottom)


def _hit(automation: ctypes.c_void_p, walker: ctypes.c_void_p, point: Pixel) -> Rect | None:
    element = ctypes.c_void_p()
    if (
        _call(
            automation,
            _ELEMENT_FROM_POINT,
            (_Point, ctypes.POINTER(ctypes.c_void_p)),
            _Point(*point),
            ctypes.byref(element),
        )
        < 0
        or not element
    ):
        _release(element)
        return None

    # A label or icon can be a separate accessible node inside a button.
    for depth in range(3):
        parent = ctypes.c_void_p()
        try:
            kind = _int_property(element, _CURRENT_CONTROL_TYPE)
            if kind in _UIA_CONTROL_TYPES:
                return _rectangle(element)
            # A document, window or pane found on empty space is already a container.
            # Climbing its ancestors adds remote calls for every miss around a button.
            if kind in (None, 50030, 50032, 50033) or depth == 2 or not walker:
                return None
            if (
                _call(
                    walker,
                    _PARENT_ELEMENT,
                    (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                    element,
                    ctypes.byref(parent),
                )
                < 0
                or not parent
            ):
                _release(parent)
                return None
        finally:
            _release(element)
        element = parent
    return None


def _edge_distance_squared(point: Pixel, rectangle: Rect) -> int:
    x, y = point
    left, top, right, bottom = rectangle
    dx = max(left - x, x - (right - 1), 0)
    dy = max(top - y, y - (bottom - 1), 0)
    return dx * dx + dy * dy


@dataclass(frozen=True, slots=True)
class _Request:
    point: Pixel
    root: int
    generation: int
    submitted: float

    def nearby(self, other: "_Request") -> bool:
        dx, dy = self.point[0] - other.point[0], self.point[1] - other.point[1]
        return self.generation == other.generation and dx * dx + dy * dy <= _REUSE_RADIUS**2


@dataclass(frozen=True, slots=True)
class _Snapshot:
    request: _Request
    started: float
    rectangles: tuple[Rect, ...]


class ButtonLookup:
    """Provide cached physical bounds near a point in the foreground app.

    One owner calls query and close from the frame thread. Provider work stays on
    a single background thread and stale or unavailable results yield an empty tuple.
    """

    def __init__(self) -> None:
        self._user32 = _load_user32()
        self.size = _display_size(self._user32)
        self._condition = Condition()
        self._pending: _Request | None = None
        self._active: _Request | None = None
        self._snapshot: _Snapshot | None = None
        self._window: int | None = None
        self._generation = 0
        self._closed = False
        self._available = True
        self._worker = Thread(target=self._run, name="gesture-button-lookup", daemon=True)
        self._worker.start()

    def _root_at(self, point: Pixel) -> int | None:
        window = self._user32.WindowFromPhysicalPoint(_Point(*point))
        if not window:
            return None
        root = self._user32.GetAncestor(window, 2) or window  # GA_ROOT
        return int(root)

    def _foreground_at(self, point: Pixel) -> int | None:
        foreground = self._user32.GetForegroundWindow()
        return int(foreground) if foreground and self._root_at(point) == foreground else None

    def query(self, x: int, y: int) -> tuple[Rect, ...]:
        """Return nearby cached rectangles and schedule a refresh without waiting for it."""
        if self._closed or not self._available:
            return ()
        point = (x, y)
        root = (
            self._foreground_at(point) if 0 <= x < self.size[0] and 0 <= y < self.size[1] else None
        )
        if root != self._window:
            self._window = root
            self._generation += 1
        if root is None:
            return ()

        now = monotonic()
        request = _Request(point, root, self._generation, now)
        snapshot = self._snapshot
        age = (
            now - snapshot.started
            if snapshot and snapshot.request.nearby(request)
            else float("inf")
        )
        if age >= _REFRESH_S and self._condition.acquire(blocking=False):
            try:
                scheduled = self._pending or self._active
                if (
                    scheduled is None
                    or not scheduled.nearby(request)
                    or now - scheduled.submitted >= _EXPIRE_S
                ):
                    self._pending = request
                    self._condition.notify()
            finally:
                self._condition.release()
        if snapshot is None or age >= _EXPIRE_S:
            return ()
        return tuple(
            rectangle
            for rectangle in snapshot.rectangles
            if _edge_distance_squared(point, rectangle) <= _RADIUS**2
        )

    def _probe(
        self,
        automation: ctypes.c_void_p,
        walker: ctypes.c_void_p,
        request: _Request,
        deadline: float,
    ) -> tuple[Rect, ...]:
        x, y = request.point
        width, height = self.size
        rectangles: dict[Rect, None] = {}
        for dx, dy in _PROBE_OFFSETS:
            if self._closed or request.generation != self._generation:
                return ()
            if monotonic() >= deadline:
                # An incomplete neighborhood can hide a competing nearby control.
                return ()
            sample = x + dx, y + dy
            if not (
                0 <= sample[0] < width
                and 0 <= sample[1] < height
                and self._root_at(sample) == request.root
            ):
                continue
            rectangle = _hit(automation, walker, sample)
            if rectangle is None:
                continue
            left, top, right, bottom = rectangle
            center = (left + right) // 2, (top + bottom) // 2
            if (
                4 <= right - left <= 140
                and 4 <= bottom - top <= 76
                and 0 <= center[0] < width
                and 0 <= center[1] < height
                and _edge_distance_squared(sample, rectangle) == 0
                and _edge_distance_squared(request.point, rectangle) <= _RADIUS**2
                and self._root_at(center) == request.root
            ):
                rectangles[rectangle] = None
        return tuple(rectangles)

    def _run(self) -> None:
        try:
            with _automation() as (automation, walker):
                while True:
                    with self._condition:
                        self._condition.wait_for(lambda: self._closed or self._pending is not None)
                        if self._closed:
                            return
                        request = self._pending
                        self._pending = None
                        self._active = request
                    assert request is not None
                    started = monotonic()
                    if (
                        request.generation == self._generation
                        and started - request.submitted < _EXPIRE_S
                        and self._foreground_at(request.point) == request.root
                    ):
                        rectangles = self._probe(
                            automation, walker, request, started + _PROBE_BUDGET_S
                        )
                        if (
                            not self._closed
                            and request.generation == self._generation
                            and self._foreground_at(request.point) == request.root
                        ):
                            self._snapshot = _Snapshot(request, started, rectangles)
                    with self._condition:
                        self._active = None
        except OSError:
            # Elevated, custom, or unavailable providers must never disable basic aiming.
            self._available = False

    def close(self) -> None:
        """Stop requesting probes and let the worker release its COM interfaces."""
        with self._condition:
            self._closed = True
            self._pending = None
            self._snapshot = None
            self._condition.notify()
        # A slow third-party provider may still be in its bounded native call.
        self._worker.join(timeout=0.15)
