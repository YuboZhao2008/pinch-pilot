"""Turn a held two-finger gesture into discrete vertical wheel input."""

from dataclasses import dataclass
from enum import Enum, auto

from .core.config import RecognitionConfig
from .core.types import Gesture, GesturePrediction, HandFrame, LandmarkIndex
from .recognition import GeometricGestureRecognizer
from .vision import PalmNormalizer

_ARM_S = 0.25
_START_DIRECTION_S = 0.10
_NEUTRAL_BEFORE_REVERSE_S = 0.15
_REVERSE_DIRECTION_S = 0.20
_COOLDOWN_S = 0.20
_REARM_POSE_S = 0.10
_MAX_FRAME_GAP_S = 0.15
_V_CONFIDENCE = 0.80
_REARM_CONFIDENCE = 0.70

# Vertical displacement in palm lengths, measured from the activation wrist.
_DEAD_ZONE = 0.22
_SPEED_THRESHOLDS = (0.50, 0.85)
_MAX_SPEED_AT = 1.0
_MIN_DETENTS_PER_SECOND = 1.25
_MAX_DETENTS_PER_SECOND = 12.0
_WHEEL_DETENT = 120
_TIME_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class ScrollState:
    """Pointer capture, signed active speed level, and signed wheel units."""

    captured: bool
    level: int | None = None
    wheel_delta: int = 0


_READY = ScrollState(False)
_CAPTURED = ScrollState(True)
_BRAKED = ScrollState(True, level=0)


class _Phase(Enum):
    READY = auto()
    ARMING = auto()
    ACTIVE = auto()
    COOLDOWN = auto()


class ScrollController:
    """Own scroll intent without moving the pointer or synthesizing input."""

    def __init__(self, recognition: RecognitionConfig | None = None) -> None:
        self._recognition = recognition or RecognitionConfig()
        self._normalizer = PalmNormalizer()
        self._recognizer = GeometricGestureRecognizer(self._normalizer, self._recognition)
        self.reset()

    def reset(self) -> None:
        """Discard any captured pose, direction, and partial detent."""
        self._phase = _Phase.READY
        self._since_s = 0.0
        self._last_frame_s: float | None = None
        self._hand_id: str | None = None
        self._neutral_y = 0.0
        self._palm_scale = 1.0
        self._rearm_pose: tuple[str, Gesture] | None = None
        self._rearm_since_s = 0.0
        self._neutral_since_s: float | None = None
        self._last_direction = 0
        self._reverse_armed = False
        self._direction = 0
        self._direction_since_s = 0.0
        self._driving = False
        self._partial_detent = 0.0

    def update(self, frame: HandFrame, button_held: bool) -> ScrollState:
        """Capture a deliberate V, drive from wrist displacement, or wait for rearm.

        While captured, suppress cursor and button input. An existing left-button
        hold owns the pointer and takes priority over scroll capture.
        """
        if button_held:
            self.reset()
            return _READY

        context = frame.context
        now = context.timestamp_s
        previous = self._last_frame_s
        self._last_frame_s = now
        dt = now - previous if previous is not None else 0.0
        continuous = 0 <= dt <= _MAX_FRAME_GAP_S + _TIME_EPSILON

        hand = (
            self._normalizer.normalize(frame.hands[0], context) if len(frame.hands) == 1 else None
        )
        prediction = self._recognizer.classify(hand) if hand is not None else None
        is_v = (
            prediction is not None
            and prediction.gesture is Gesture.TWO_FINGER
            and prediction.confidence >= _V_CONFIDENCE
        )

        if self._phase in (_Phase.ARMING, _Phase.ACTIVE) and (
            not continuous or not is_v or prediction is None or prediction.hand_id != self._hand_id
        ):
            self._phase = _Phase.COOLDOWN
            self._since_s = now
            self._brake()
        if self._phase is _Phase.COOLDOWN:
            if dt < 0:
                self._since_s = now
            return self._rearm(now, prediction, continuous)
        if not is_v or hand is None:
            return _READY

        wrist = hand.source.landmarks[LandmarkIndex.WRIST]
        y = wrist.y * context.image_height / context.image_width
        if self._phase is _Phase.READY:
            self._phase = _Phase.ARMING
            self._since_s = now
            self._hand_id = hand.source.hand_id
            return _CAPTURED
        if self._phase is _Phase.ARMING:
            if not _elapsed(now, self._since_s, _ARM_S):
                return _CAPTURED
            self._phase = _Phase.ACTIVE
            self._neutral_y = y
            self._palm_scale = hand.scale
            return _BRAKED

        displacement = (self._neutral_y - y) / self._palm_scale
        return self._drive(displacement, now, dt)

    def _rearm(
        self, now: float, prediction: GesturePrediction | None, continuous: bool
    ) -> ScrollState:
        if not continuous:
            self._rearm_pose = None
        if (
            prediction is None
            or prediction.gesture not in (Gesture.POINT, Gesture.OPEN_PALM)
            or prediction.confidence < _REARM_CONFIDENCE
            or prediction.pinch_distance is None
            or prediction.pinch_distance < self._recognition.pinch_exit_threshold
        ):
            self._rearm_pose = None
            return _CAPTURED

        pose = prediction.hand_id, prediction.gesture
        if pose != self._rearm_pose:
            self._rearm_pose = pose
            self._rearm_since_s = now
        if _elapsed(now, self._since_s, _COOLDOWN_S) and _elapsed(
            now, self._rearm_since_s, _REARM_POSE_S
        ):
            self.reset()
            return _READY
        return _CAPTURED

    def _brake(self) -> None:
        self._direction = 0
        self._driving = False
        self._partial_detent = 0.0

    def _drive(self, displacement: float, now: float, dt: float) -> ScrollState:
        distance = abs(displacement)
        if distance <= _DEAD_ZONE:
            self._brake()
            if self._neutral_since_s is None:
                self._neutral_since_s = now
            elif _elapsed(now, self._neutral_since_s, _NEUTRAL_BEFORE_REVERSE_S):
                self._reverse_armed = True
            return _BRAKED

        self._neutral_since_s = None
        direction = 1 if displacement > 0 else -1
        reversing = self._last_direction not in (0, direction)
        if reversing and not self._reverse_armed:
            self._brake()
            return _BRAKED
        if not reversing:
            self._reverse_armed = False

        if direction != self._direction:
            self._brake()
            self._direction = direction
            self._direction_since_s = now
            return _BRAKED

        level = 1 + sum(distance >= threshold for threshold in _SPEED_THRESHOLDS)
        if not self._driving:
            dwell = _REVERSE_DIRECTION_S if reversing else _START_DIRECTION_S
            if not _elapsed(now, self._direction_since_s, dwell):
                return _BRAKED
            self._driving = True
            self._last_direction = direction
            self._reverse_armed = False
            return ScrollState(True, direction * level)

        travel = min(1.0, (distance - _DEAD_ZONE) / (_MAX_SPEED_AT - _DEAD_ZONE))
        rate = (
            _MIN_DETENTS_PER_SECOND
            + (_MAX_DETENTS_PER_SECOND - _MIN_DETENTS_PER_SECOND) * travel**2
        )
        self._partial_detent += dt * rate
        detents = int(self._partial_detent + _TIME_EPSILON)
        self._partial_detent = max(0.0, self._partial_detent - detents)
        return ScrollState(True, direction * level, direction * detents * _WHEEL_DETENT)


def _elapsed(now: float, since: float, dwell: float) -> bool:
    return now - since + _TIME_EPSILON >= dwell
