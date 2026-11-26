"""Scroll with wrist travel while thumb and middle fingertips touch."""

from dataclasses import dataclass
from math import dist, hypot, isfinite, trunc
from statistics import median

from .core.types import HandFrame, LandmarkIndex

# Fingertip gaps and stroke lengths are fractions of a palm length.
_FINGER_MARGIN = 0.08
_PALMS_PER_NOTCH = 0.15
_CONFIRM_S = 0.030
_RECOVERY_S = 0.075
_CLEAR_OPEN_MARGIN = 0.16
_RELEASE_SETTLE_S = 0.12


@dataclass(frozen=True, slots=True)
class ScrollAction:
    captured: bool = False
    wheel: int = 0
    status: str = ""
    engaged: bool = False


class PinchScroll:
    """Recognize one hand and reserve the pointer from pinch onset through release."""

    def __init__(self, *, enter: float = 0.36, exit: float = 0.52) -> None:
        if (
            any(
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not isfinite(value)
                for value in (enter, exit)
            )
            or not 0 < enter < exit
        ):
            raise ValueError("middle pinch thresholds must satisfy 0 < enter < exit")
        self._enter = enter
        self._exit = exit
        self._hand_id: str | None = None
        self._last_time = 0.0
        self._ready = False
        self._start: float | None = None
        self._pause_since: float | None = None
        self._settle_until = 0.0
        self._direction = 0
        self._reverse_since: float | None = None
        self._step = 1.0
        self._anchor = 0.0
        self._history: list[float] = []

    def _stop(self, now: float) -> None:
        if self._start is not None:
            # Keep the same recoil window even when a possible opening takes
            # a few observations to distinguish from a camera artifact.
            brake_at = self._pause_since if self._pause_since is not None else now
            self._settle_until = brake_at + _RELEASE_SETTLE_S
        self._ready = False
        self._start = None
        self._pause_since = None
        self._history.clear()
        self._direction = 0
        self._reverse_since = None

    def _pause(self, now: float) -> ScrollAction:
        if self._pause_since is None:
            self._pause_since = now
        # A later trusted sample reanchors. Never emit travel across an
        # ambiguous or corrupted observation, even if contact recovers.
        self._history.clear()
        self._reverse_since = None
        return ScrollAction(True, status="Scroll paused")

    def update(self, frame: HandFrame, button_held: bool = False) -> ScrollAction:
        ctx = frame.context
        now = ctx.timestamp_s
        hand = frame.hands[0] if len(frame.hands) == 1 else None
        identity = hand.hand_id if hand is not None else None
        if identity != self._hand_id or not 0 <= now - self._last_time <= 0.20:
            self._stop(now)
        self._hand_id, self._last_time = identity, now
        if button_held or hand is None:
            self._stop(now)
            return ScrollAction()

        aspect = ctx.image_height / ctx.image_width
        points = hand.landmarks

        def point(index: LandmarkIndex) -> tuple[float, float, float]:
            p = points[index]
            return p.x, p.y * aspect, p.z

        wrist = point(LandmarkIndex.WRIST)
        palm = dist(wrist, point(LandmarkIndex.MIDDLE_MCP))
        if palm < 1e-6:
            self._stop(now)
            return ScrollAction(captured=now < self._settle_until)
        thumb = point(LandmarkIndex.THUMB_TIP)
        middle_tip = point(LandmarkIndex.MIDDLE_TIP)
        middle = dist(thumb, middle_tip) / palm
        index = dist(thumb, point(LandmarkIndex.INDEX_TIP)) / palm
        y = wrist[1]

        open_middle = middle >= self._exit
        nearer_middle = index > middle + _FINGER_MARGIN
        nearer_index = index + _FINGER_MARGIN < middle
        if self._start is not None:
            # Apparent depth alone can spike on two overlapping tips. A wide
            # opening corroborated in the image or a closer index contact is
            # definite release. All other uncertain frames brake immediately.
            planar_gap = hypot(thumb[0] - middle_tip[0], thumb[1] - middle_tip[1]) / palm
            clear_open = middle >= self._exit + _CLEAR_OPEN_MARGIN and planar_gap >= self._exit
            index_contact = nearer_index and index <= self._exit
            expired = self._pause_since is not None and now - self._pause_since >= _RECOVERY_S
            if clear_open or index_contact or expired:
                self._stop(now)
            elif (
                open_middle
                or not nearer_middle
                or (self._history and abs(y - self._history[-1]) > palm)
            ):
                return self._pause(now)

        if open_middle:
            self._ready = True
        if now < self._settle_until:
            return ScrollAction(True, status="Released")
        if self._start is None:
            if middle > self._enter or nearer_index:
                return ScrollAction()
            if not self._ready or not nearer_middle:
                return ScrollAction(True, status="Separate fingertips")
            self._start = now
            self._ready = False

        self._pause_since = None
        if now - self._start < _CONFIRM_S:
            return ScrollAction(True, status="Middle pinch")
        if not self._history:
            self._anchor = y
            self._history = [y, y]
            self._step = palm * _PALMS_PER_NOTCH
            return ScrollAction(True, status="Scroll ready", engaged=True)
        self._history.append(y)
        confirmed = median(self._history)
        self._history = self._history[-2:]
        notches = trunc((self._anchor - confirmed) / self._step)
        direction = (notches > 0) - (notches < 0)
        if direction and self._direction == -direction:
            # Veto a short opposite stroke as the fingers start to separate.
            if self._reverse_since is None:
                self._reverse_since = now
            if now - self._reverse_since < 0.055:
                return ScrollAction(True, status="Scroll ready", engaged=True)
        self._reverse_since = None
        if direction:
            self._direction = direction
        self._anchor -= notches * self._step
        wheel = max(-4, min(4, notches)) * 120
        status = "Scroll ready"
        if wheel:
            status = "Scroll up" if wheel > 0 else "Scroll down"
        return ScrollAction(True, wheel, status, engaged=True)
