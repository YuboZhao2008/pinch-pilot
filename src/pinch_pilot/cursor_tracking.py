"""Translate one unmirrored hand observation into desktop cursor intent."""

from math import dist, expm1, hypot, isfinite

from pinch_pilot.core.config import RecognitionConfig, SmoothingConfig
from pinch_pilot.core.types import HandLandmarks, LandmarkIndex
from pinch_pilot.temporal.filtering import OneEuroFilter, PointerFilterConfig

_PINCH_CONFIRM_S = 0.030
_CONTACT_WINDOW_S = 0.095
_DEPTH_CONFIRM_S = 0.055
_DRAG_DISTANCE = 0.008  # wrist travel at the reference palm size
_MAX_TRACK_GAP_S = 0.25
_CAMERA_X_BOUNDS = (0.15, 0.85)
_CAMERA_Y_BOUNDS = (0.30, 0.85)
_SWEEP_START = 0.004
_SWEEP_FULL = 0.013
_BASE_GAIN = 0.70
_REFERENCE_PALM_SIZE = 0.13
_MAX_DEPTH_GAIN = 2.20
_PALM_SIZE_SMOOTHING_S = 0.12

type _CameraPoint = tuple[float, float, float]


class CursorTracker:
    """Use palm-stabilized wrist motion and a thumb-index pinch for the left button."""

    def __init__(
        self,
        smoothing: SmoothingConfig | None = None,
        recognition: RecognitionConfig | None = None,
        *,
        sensitivity: float = 3.0,
    ) -> None:
        if not 1 <= sensitivity <= 6:
            raise ValueError("cursor sensitivity must be between 1 and 6")
        self.sensitivity = sensitivity
        self._desktop: tuple[float, float] | None = None
        self.recognition = recognition or RecognitionConfig()
        self.smoothing = smoothing or SmoothingConfig()
        self._filter = OneEuroFilter(
            PointerFilterConfig(
                min_cutoff=self.smoothing.min_cutoff,
                beta=self.smoothing.beta,
                derivative_cutoff=self.smoothing.derivative_cutoff,
            )
        )
        self.reset()

    def reset(self) -> None:
        """Forget the prior hand and discard any pending or held pinch."""
        self._filter.reset()
        self._velocity = (0.0, 0.0)
        self._sweep = (0.0, 0.0)
        self._wrist: tuple[float, float] | None = None
        self._drag_wrist = (0.0, 0.0)
        self._palm_basis: tuple[float, float] | None = None
        self._knuckles: tuple[_CameraPoint, _CameraPoint] | None = None
        self._palm_edges: _CameraPoint | None = None
        self._palm_size: float | None = None
        self._depth_gain = 1.0
        self._image_wrist: tuple[float, float] | None = None
        self._motion_wrist: tuple[float, float] | None = None
        self._hand_id: str | None = None
        self._last_seen_s: float | None = None
        self._output: tuple[float, float] | None = None
        self._clear_pinch()

    def _clear_pinch(self) -> None:
        self._transition_since_s: float | None = None
        self._borderline_contact = False
        self._firm_contact = False
        self._armed = False
        self._pressed = False
        self._dragging = False
        self._anchor = (0.0, 0.0)
        self._start_position = (0.0, 0.0)
        self._reset_release()

    def _reset_release(self) -> None:
        self._close_gap = self.recognition.pinch_enter_threshold
        self._open_gap = min(self.recognition.pinch_exit_threshold, self._close_gap + 0.07)
        self._contact_xy = self._close_gap
        self._previous_xy = self._close_gap
        self._depth_open_since: float | None = None
        self._previous_gap = self._close_gap
        self._opening = False

    def _separated(self, gap: float | None, xy: float, now: float) -> bool:
        if self._pressed and gap is not None:
            # Estimated depth can briefly jump while the tips still overlap on screen.
            if gap >= self._open_gap and xy <= self._contact_xy + 0.06 and gap - xy >= 0.10:
                if self._depth_open_since is None:
                    self._depth_open_since = now
                if now - self._depth_open_since < _DEPTH_CONFIRM_S:
                    self._opening = True
                    return False
            else:
                if self._depth_open_since is not None:
                    self._opening = False
                self._depth_open_since = None
            if gap <= self._close_gap:
                self._contact_xy = min(self._contact_xy, max(self._previous_xy, xy))
            self._previous_xy = xy
        if gap is None or gap >= self.recognition.pinch_exit_threshold:
            self._reset_release()
            return True
        if not self._pressed:
            return gap >= self._open_gap

        # Use two contact samples so one low landmark estimate cannot shorten a drag.
        enter = self.recognition.pinch_enter_threshold
        contact = max(self._previous_gap, gap)
        self._previous_gap = gap
        self._open_gap = min(self._open_gap, max(0.8 * enter, contact + 0.10))
        was_opening = self._opening
        self._opening = gap >= self._open_gap
        if not (was_opening and self._opening):
            return False
        # Shallow releases can still fall inside the calibrated entry range.
        # Require a fresh closing motion before another button-down.
        self._close_gap = min(enter, self._open_gap - min(0.06, 0.2 * self._open_gap))
        self._opening = False
        return True

    def place_pointer(self, x: float, y: float) -> None:
        """Reanchor at a normalized desktop position and clear motion and pinch."""
        if not isfinite(x) or not isfinite(y):
            raise ValueError("pointer coordinates must be finite")
        self.reset()
        self._desktop = _screen_fraction(x, 0, 1), _screen_fraction(y, 0, 1)
        self._output = self._desktop

    def correct_aim(self, x: float, y: float) -> bool:
        """Adjust a live aim point without rebasing motion or interrupting pinch."""
        if not isfinite(x) or not isfinite(y):
            raise ValueError("pointer coordinates must be finite")
        if (
            self._hand_id is None
            or self._output is None
            or self._transition_since_s is not None
            or self._pressed
        ):
            return False
        self._desktop = self._output = (_screen_fraction(x, 0, 1), _screen_fraction(y, 0, 1))
        return True

    def update(
        self,
        hand: HandLandmarks | None,
        timestamp_s: float,
        *,
        image_aspect: float = 1.0,
        aim_only: bool = False,
    ) -> tuple[float, float, bool] | None:
        """Return desktop cursor fractions and the debounced held state.

        A first observation places the pointer. Subsequent wrist deltas are scaled
        by apparent palm size. Reacquisition retains the last desktop position.

        Set image_aspect to the source height divided by width. A missing hand
        returns None and immediately clears the held state. A new identity or
        discontinuous timestamp starts the debounce again. Aim-only updates
        retain the motion state and disarm pinch until a new open observation.
        """
        if not isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if not isfinite(image_aspect) or image_aspect <= 0:
            raise ValueError("image_aspect must be finite and positive")
        if hand is None:
            if self._output is not None:
                self._desktop = self._output
            self.reset()
            return None
        release_at = None
        if (
            self._hand_id != hand.hand_id
            or self._last_seen_s is None
            or not 0 <= timestamp_s - self._last_seen_s <= _MAX_TRACK_GAP_S
        ):
            if self._output is not None:
                self._desktop = self._output
            if self._pressed:
                release_at = self._output
            self.reset()
        self._hand_id = hand.hand_id

        position, wrist_position = self._motion(hand, timestamp_s, image_aspect)
        if aim_only:
            self._clear_pinch()
            self._output = position
            return *position, False
        distance, projected = _pinch_gaps(hand, image_aspect, LandmarkIndex.INDEX_TIP)
        if self._separated(distance, projected, timestamp_s):
            # Deliver button-up at the last emitted location even if release moves the wrist.
            if self._pressed and self._output is not None:
                position = self._desktop = self._output
            # After releasing, require another separated sample before rearming.
            # A single noisy open frame cannot generate a second click.
            self._armed = distance is not None and not self._pressed
            self._pressed = self._dragging = False
            self._transition_since_s = None
        elif self._armed:
            if self._pressed:
                if self._opening and self._output is not None:
                    position = self._output
                elif dist(wrist_position, self._start_position) >= _DRAG_DISTANCE:
                    self._dragging = True
                if not self._dragging:
                    position = self._anchor
            elif distance is not None and distance <= self._close_gap:
                firm = distance <= 0.8 * self._close_gap
                confirm_s = (
                    0.014
                    if firm and self._firm_contact and not self._borderline_contact
                    else _PINCH_CONFIRM_S
                )
                if self._transition_since_s is None or (
                    self._borderline_contact
                    and timestamp_s - self._transition_since_s > _CONTACT_WINDOW_S
                ):
                    self._transition_since_s = timestamp_s
                    self._anchor = self._output or position
                    self._start_position = wrist_position
                elif timestamp_s - self._transition_since_s >= confirm_s:
                    self._pressed = True
                    self._reset_release()
                    self._previous_gap = distance
                    self._contact_xy = self._previous_xy = projected
                self._firm_contact = firm
                self._borderline_contact = False
                position = self._anchor
            elif (
                self._transition_since_s is not None
                and not self._borderline_contact
                and timestamp_s - self._transition_since_s <= _CONTACT_WINDOW_S
                and distance is not None
                and distance <= self._close_gap + 0.05
            ):
                # One borderline sample can bridge two contacts but cannot confirm a click.
                self._borderline_contact = True
                position = self._anchor
            else:
                self._transition_since_s = None
        if release_at is not None:
            position = release_at
        self._output = position
        return *position, self._pressed

    def _motion(
        self, hand: HandLandmarks, timestamp_s: float, image_aspect: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        wrist = hand.landmarks[LandmarkIndex.WRIST]
        dt = timestamp_s - self._last_seen_s if self._last_seen_s is not None else 0.0
        wx, compensated_y = self._compensated_wrist(hand, image_aspect, dt)
        wy = compensated_y / image_aspect
        if self.smoothing.enabled:
            if self.smoothing.adaptive:
                filtered_x, filtered_y = self._filter.filter(wx, wy, timestamp_s)
                # Leave extra smoothing for fine aiming, but shed its tail during a sweep.
                sweep = self._sweep_evidence()
                speed = min(1.0, hypot(*self._velocity) / 0.24)
                fast_lag = 0.0016 / self._depth_gain
                lag_limit = 0.004 - (0.004 - fast_lag) * speed * sweep
                lag = hypot(wx - filtered_x, (wy - filtered_y) * image_aspect)
                weight = min(1.0, lag_limit / lag) if lag else 1.0
                wx += (filtered_x - wx) * weight
                wy += (filtered_y - wy) * weight
            elif self._wrist is not None and self._last_seen_s is not None:
                alpha = 1 - (1 - self.smoothing.alpha) ** (30 * dt)
                wx = self._wrist[0] + alpha * (wx - self._wrist[0])
                wy = self._wrist[1] + alpha * (wy - self._wrist[1])
        if self._desktop is None:
            self._desktop = (
                _screen_fraction(1.0 - wrist.x, *_CAMERA_X_BOUNDS),
                _screen_fraction(wrist.y, *_CAMERA_Y_BOUNDS),
            )
        elif self._wrist is not None and self._last_seen_s is not None:
            if dt > 0:
                # Apply distance compensation after filtering camera-space jitter.
                dx = (self._wrist[0] - wx) * self._depth_gain
                dy = (wy - self._wrist[1]) * self._depth_gain
                drag_x, drag_y = self._drag_wrist
                self._drag_wrist = (drag_x - dx, drag_y + dy * image_aspect)
                # Average signed velocity so alternating landmark noise cancels.
                weight = -expm1(-dt / 0.025)
                vx, vy = self._velocity
                vx += weight * (dx / dt - vx)
                vy += weight * (dy * image_aspect / dt - vy)
                self._velocity = vx, vy
                speed = hypot(vx, vy)
                # A rapid but short wobble should still use the fine-motion gain.
                sy = dy * image_aspect
                sweep_x, sweep_y = self._sweep
                if dx * sweep_x + sy * sweep_y <= 0:
                    sweep_x = sweep_y = 0.0
                self._sweep = (sweep_x + dx, sweep_y + sy)
                evidence = self._sweep_evidence()
                distant = _screen_fraction(self._depth_gain, 1.0, 1.25)
                full_speed = 0.255 if self._pressed else 0.255 - 0.025 * distant
                fraction = _screen_fraction(speed, 0.035, full_speed) * evidence
                blend = fraction * fraction * (3.0 - 2.0 * fraction)
                # Keep small corrections in camera units while letting
                # coherent motion use the full distance compensation.
                base_gain = _BASE_GAIN if self._pressed else _BASE_GAIN / self._depth_gain
                gain = base_gain + (self.sensitivity - base_gain) * blend
                self._desktop = (
                    _screen_fraction(self._desktop[0] + gain * dx / 0.70, 0, 1),
                    _screen_fraction(self._desktop[1] + gain * dy / 0.55, 0, 1),
                )
        self._wrist = wx, wy
        self._last_seen_s = timestamp_s
        return self._desktop, self._drag_wrist

    def _sweep_evidence(self) -> float:
        travel = hypot(*self._sweep)
        evidence = _screen_fraction(travel, _SWEEP_START, _SWEEP_FULL)
        # A farther hand needs some actual travel in the image before
        # acceleration may amplify what could be a few shaky camera pixels.
        far_weight = _screen_fraction(self._depth_gain, 1.45, 1.75)
        far_evidence = _screen_fraction(travel / self._depth_gain, 0.0075, 0.0145)
        return evidence * (1 - far_weight * (1 - far_evidence))

    def _compensated_wrist(
        self, hand: HandLandmarks, aspect: float, dt: float
    ) -> tuple[float, float]:
        """Remove apparent perspective motion before the image-space filter."""
        previous_motion = self._motion_wrist
        if dt == 0 and previous_motion is not None:
            return previous_motion

        wrist = _coordinates(hand, LandmarkIndex.WRIST, aspect)
        index = _coordinates(hand, LandmarkIndex.INDEX_MCP, aspect)
        pinky = _coordinates(hand, LandmarkIndex.PINKY_MCP, aspect)
        span = dist(index, pinky)
        wx, wy = (
            self._stabilize_wrist(wrist, index, pinky, span, dt)
            if self.smoothing.enabled
            else wrist[:2]
        )
        previous_image, self._image_wrist = self._image_wrist, (wx, wy)
        previous_edges, self._palm_edges = self._palm_edges, None
        stable_wrist = (wx, wy, wrist[2])
        edges = span, dist(stable_wrist, index), dist(stable_wrist, pinky)
        smallest, largest = min(edges), max(edges)
        if smallest >= 0.025 and largest <= 2.5 * smallest:
            self._palm_edges = edges
            median = sum(edges) - smallest - largest
            if self._palm_size is None:
                self._palm_size = median
            else:
                weight = -expm1(-dt / _PALM_SIZE_SMOOTHING_S)
                self._palm_size += weight * (median - self._palm_size)

        palm_size = self._palm_size or _REFERENCE_PALM_SIZE
        # Preserve normal desk sensitivity. Apparent size can boost the reach
        # of a distant hand but cannot attenuate movement near the camera.
        self._depth_gain = min(_MAX_DEPTH_GAIN, max(1.0, _REFERENCE_PALM_SIZE / palm_size))
        if previous_image is None or previous_motion is None:
            self._motion_wrist = wx, wy
            return self._motion_wrist

        dx, dy = wx - previous_image[0], wy - previous_image[1]
        if previous_edges is not None and self._palm_edges is not None:
            # All three edges must agree on a depth change. Subtract the
            # predicted radial drift when it matches the observed travel.
            rate = _coherent_scale_change(previous_edges, self._palm_edges)
            if rate:
                depth_x = (previous_image[0] - 0.5) * rate
                depth_y = (previous_image[1] - 0.5 * aspect) * rate
                depth_squared = depth_x * depth_x + depth_y * depth_y
                if depth_squared:
                    observed = (dx * depth_x + dy * depth_y) / depth_squared
                    # Around the predicted displacement, subtract it in full
                    # so symmetric wrist noise cannot leave a one-way drift.
                    correction = min(1.0, max(0.0, observed) + max(0.0, observed - 0.5))
                    dx -= correction * depth_x
                    dy -= correction * depth_y

        self._motion_wrist = previous_motion[0] + dx, previous_motion[1] + dy
        return self._motion_wrist

    def _stabilize_wrist(
        self, wrist: _CameraPoint, index: _CameraPoint, pinky: _CameraPoint, span: float, dt: float
    ) -> tuple[float, float]:
        wx, wy, wz = wrist
        previous_knuckles, self._knuckles = self._knuckles, (index, pinky)
        ax, ay, az = pinky[0] - index[0], pinky[1] - index[1], pinky[2] - index[2]
        if span < 0.01:
            self._palm_basis = None
            return wx, wy

        dx, dy, dz = wx - index[0], wy - index[1], wz - index[2]
        along = (dx * ax + dy * ay + dz * az) / (span * span)
        rx, ry, rz = dx - along * ax, dy - along * ay, dz - along * az
        radius = hypot(rx, ry, rz)
        if radius < 0.005:
            self._palm_basis = None
            return wx, wy
        radial = radius / span
        if self._palm_basis is None or previous_knuckles is None:
            self._palm_basis = along, radial
            return wx, wy

        # One knuckle moving far more than its neighbor cannot corroborate a
        # correction. A translation or palm rotation normally moves both joints.
        index_step = dist(index, previous_knuckles[0])
        pinky_step = dist(pinky, previous_knuckles[1])
        if abs(index_step - pinky_step) > 0.006 + min(index_step, pinky_step):
            return wx, wy

        # The two palm proportions survive rigid 3D rotation and uniform scale
        # changes. Use the measured wrist to orient the radial component.
        anchor_along, anchor_radial = self._palm_basis
        radial_scale = anchor_radial / radial
        change_x = anchor_along * ax + radial_scale * rx - dx
        change_y = anchor_along * ay + radial_scale * ry - dy
        correction = hypot(change_x, change_y)
        strength = min(0.8, 0.005 / correction) if correction else 0.8

        # Slowly relearn the palm shape as the viewing angle changes.
        adapt = -expm1(-dt / 0.35)
        self._palm_basis = (
            anchor_along + adapt * (along - anchor_along),
            anchor_radial + adapt * (radial - anchor_radial),
        )
        return wx + strength * change_x, wy + strength * change_y


def _coherent_scale_change(previous: _CameraPoint, current: _CameraPoint) -> float:
    span_change = current[0] / previous[0] - 1.0
    if not 0.0005 <= abs(span_change) <= 0.16:
        return 0.0
    for before, after in zip(previous[1:], current[1:], strict=True):
        change = after / before - 1.0
        if abs(change - span_change) > 0.01 + 0.5 * abs(span_change):
            return 0.0
    return span_change


def _screen_fraction(value: float, lower: float, upper: float) -> float:
    return min(1.0, max(0.0, (value - lower) / (upper - lower)))


def _coordinates(hand: HandLandmarks, index: LandmarkIndex, aspect: float) -> _CameraPoint:
    point = hand.landmarks[index]
    return point.x, point.y * aspect, point.z


def _pinch_gaps(
    hand: HandLandmarks,
    image_aspect: float,
    tip: LandmarkIndex,
) -> tuple[float | None, float]:
    """3D and projected fingertip distances using the same palm-length reference."""
    wrist = _coordinates(hand, LandmarkIndex.WRIST, image_aspect)
    middle = _coordinates(hand, LandmarkIndex.MIDDLE_MCP, image_aspect)
    palm = dist(wrist, middle)
    if palm < 1e-6:
        return None, 0.0
    thumb = _coordinates(hand, LandmarkIndex.THUMB_TIP, image_aspect)
    finger = _coordinates(hand, tip, image_aspect)
    return dist(thumb, finger) / palm, hypot(thumb[0] - finger[0], thumb[1] - finger[1]) / palm


def pinch_ratio(
    hand: HandLandmarks, image_aspect: float, tip: LandmarkIndex = LandmarkIndex.INDEX_TIP
) -> float | None:
    """Return thumb-to-fingertip distance in palm lengths, or None for a collapsed palm."""
    return _pinch_gaps(hand, image_aspect, tip)[0]
