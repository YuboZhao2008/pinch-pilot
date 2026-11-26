from dataclasses import replace
from math import cos, hypot, sin
from random import Random

import pytest

from pinch_pilot.core.config import RecognitionConfig, SmoothingConfig
from pinch_pilot.core.types import (
    FrameContext,
    Gesture,
    HandLandmarks,
    Landmark3D,
    LandmarkIndex,
)
from pinch_pilot.cursor_tracking import CursorTracker, pinch_ratio
from pinch_pilot.training.augmentation import source_observation
from pinch_pilot.training.fixtures import synthetic_samples

_CONTEXT = FrameContext(1, 0, 640, 480)
_ASPECT = _CONTEXT.image_height / _CONTEXT.image_width


def _hand(
    gesture: Gesture, *, x: float = 0.5, y: float = 0.575, scale: float = 0.20
) -> HandLandmarks:
    sample = next(sample for sample in synthetic_samples() if sample.label is gesture)
    return replace(
        source_observation(sample, _CONTEXT, scale=scale, translation=(x, y)), hand_id="hand"
    )


def _held(tracker: CursorTracker, hand: HandLandmarks, timestamp_s: float) -> bool:
    cursor = tracker.update(hand, timestamp_s, image_aspect=_ASPECT)
    assert cursor is not None
    return cursor[2]


@pytest.mark.parametrize(
    ("x", "y", "screen"),
    [
        (0.5, 0.575, (0.5, 0.5)),
        (0.15, 0.30, (1.0, 0.0)),
        (0.85, 0.85, (0.0, 1.0)),
        (1.2, -0.1, (0.0, 0.0)),
    ],
)
def test_cursor_uses_mirrored_wrist_inside_comfortable_bounds(
    x: float, y: float, screen: tuple[float, float]
) -> None:
    cursor = CursorTracker().update(_hand(Gesture.POINT, x=x, y=y), 0, image_aspect=_ASPECT)
    assert cursor is not None
    assert cursor[:2] == pytest.approx(screen)
    assert cursor[2] is False


def test_tap_locks_target_and_drag_starts_only_after_deliberate_motion() -> None:
    tracker = CursorTracker(SmoothingConfig(enabled=False))

    def sample(gesture: Gesture, time: float, x: float) -> tuple[float, float, bool]:
        result = tracker.update(_hand(gesture, x=x), time, image_aspect=_ASPECT)
        assert result is not None
        return result

    aim = sample(Gesture.OPEN_PALM, 0, 0.5)
    assert sample(Gesture.PINCH, 0.03, 0.502) == aim
    down = sample(Gesture.PINCH, 0.065, 0.504)
    assert down == (*aim[:2], True)
    assert sample(Gesture.PINCH, 0.09, 0.501) == down
    assert sample(Gesture.OPEN_PALM, 0.12, 0.511) == aim
    sample(Gesture.OPEN_PALM, 0.14, 0.511)
    sample(Gesture.PINCH, 0.16, 0.511)
    assert sample(Gesture.PINCH, 0.20, 0.511)[2]
    dragged = sample(Gesture.PINCH, 0.24, 0.65)
    assert dragged[0] < aim[0] - 0.1 and dragged[2]
    assert sample(Gesture.OPEN_PALM, 0.28, 0.66) == (*dragged[:2], False)


@pytest.mark.parametrize("break_type", ["missing", "new-hand", "time-gap", "collapsed"])
def test_tracking_discontinuity_requires_open_before_repress(break_type: str) -> None:
    tracker = CursorTracker()
    pinch = _hand(Gesture.PINCH)
    opened = _hand(Gesture.OPEN_PALM)
    assert not _held(tracker, pinch, 0)
    assert not _held(tracker, pinch, 0.1)
    assert not _held(tracker, opened, 0.13)
    assert not _held(tracker, pinch, 0.16)
    assert _held(tracker, pinch, 0.20)
    now = 0.24
    if break_type == "missing":
        assert tracker.update(None, 0.23) is None
    elif break_type == "new-hand":
        pinch = replace(pinch, hand_id="other")
        opened = replace(opened, hand_id="other")
    elif break_type == "time-gap":
        now = 0.60
    else:
        points = list(pinch.landmarks)
        points[LandmarkIndex.MIDDLE_MCP] = points[LandmarkIndex.WRIST]
        assert not _held(tracker, replace(pinch, landmarks=tuple(points)), 0.23)
    assert not _held(tracker, pinch, now)
    assert not _held(tracker, pinch, now + 0.05)
    assert not _held(tracker, opened, now + 0.10)
    assert not _held(tracker, pinch, now + 0.15)
    assert _held(tracker, pinch, now + 0.20)


def test_single_noisy_contact_cannot_press() -> None:
    tracker = CursorTracker()
    opened, pinch = _hand(Gesture.OPEN_PALM), _hand(Gesture.PINCH)
    for frame, hand in enumerate((opened, pinch, opened, pinch, opened)):
        assert not _held(tracker, hand, frame / 30)


def test_release_noise_cannot_start_a_second_press() -> None:
    tracker = CursorTracker()
    opened, pinch = _hand(Gesture.OPEN_PALM), _hand(Gesture.PINCH)
    poses = [opened, pinch, pinch, opened, pinch, pinch, opened, opened, pinch, pinch]
    states = [_held(tracker, hand, frame / 30) for frame, hand in enumerate(poses)]
    assert states == [False, False, True, False, False, False, False, False, False, True]


@pytest.mark.parametrize("adaptive", [True, False])
def test_wrist_jitter_and_reacquisition(adaptive: bool) -> None:
    tracker = CursorTracker(SmoothingConfig(adaptive=adaptive))
    raw = CursorTracker(SmoothingConfig(enabled=False))
    positions: list[float] = []
    raw_positions: list[float] = []
    for index in range(60):
        x = 0.503 if index % 2 else 0.497
        hand = _hand(Gesture.OPEN_PALM, x=x)
        smooth = tracker.update(hand, index / 30)
        direct = raw.update(hand, index / 30)
        assert smooth and direct
        if index >= 30:
            positions.append(smooth[0])
            raw_positions.append(direct[0])
    assert max(positions) - min(positions) < 0.0024
    assert max(positions) - min(positions) < (max(raw_positions) - min(raw_positions)) / 3
    tracker.update(None, 2)
    hand = _hand(Gesture.OPEN_PALM, x=0.8)
    reacquired = tracker.update(hand, 2.1)
    assert reacquired is not None and reacquired[0] == positions[-1]


@pytest.mark.parametrize("fps", [20, 30, 60])
def test_fast_sweep_travels_far_and_slow_corrections_stay_precise(fps: int) -> None:
    def travel(distance: float, duration: float) -> float:
        tracker = CursorTracker()
        frames = round(duration * fps)
        for i in range(frames + fps):
            x = 0.5 - distance * min(i / frames, 1)
            cursor = tracker.update(
                _hand(Gesture.OPEN_PALM, x=x, scale=0.12), i / fps, image_aspect=_ASPECT
            )
        assert cursor is not None
        return cursor[0] - 0.5

    assert 0.46 < travel(0.12, 0.3) <= 0.5
    assert travel(0.006, 1) == pytest.approx(0.006, abs=0.0001)


def test_screen_edge_reverses_without_traversing_unused_camera_area() -> None:
    tracker = CursorTracker()
    for i in range(21):
        p = tracker.update(
            _hand(Gesture.OPEN_PALM, x=0.5 - i * 0.015, scale=0.12), i / 30, image_aspect=_ASPECT
        )
    assert p and p[0] == 1
    for i in range(1, 6):
        p = tracker.update(
            _hand(Gesture.OPEN_PALM, x=0.2 + i * 0.004, scale=0.12),
            (20 + i) / 30,
            image_aspect=_ASPECT,
        )
    assert p and p[0] < 0.99


def test_palm_landmarks_stabilize_wrist_noise_and_reject_a_knuckle_outlier() -> None:
    tracker = CursorTracker()
    hand = _hand(Gesture.OPEN_PALM)
    first = tracker.update(hand, 0, image_aspect=_ASPECT)
    assert first is not None
    for frame in range(1, 52):
        points = list(hand.landmarks)
        if frame % 8 == 0:
            index = LandmarkIndex.PINKY_MCP
            points[index] = replace(points[index], x=points[index].x + 0.02)
        else:
            index = LandmarkIndex.WRIST
            delta = -0.004 if frame % 2 else 0.004
            points[index] = replace(points[index], x=points[index].x + delta)
        cursor = tracker.update(
            replace(hand, landmarks=tuple(points)), frame / 60, image_aspect=_ASPECT
        )
        assert cursor is not None
        assert abs(cursor[0] - first[0]) < 0.001


def test_palm_tilt_keeps_pointer_and_pinch_anchored() -> None:
    tracker = CursorTracker()
    opened, pinch = _hand(Gesture.OPEN_PALM), _hand(Gesture.PINCH)
    target = tracker.update(opened, 0, image_aspect=_ASPECT)
    assert target is not None
    assert not _held(tracker, pinch, 0.03)
    assert _held(tracker, pinch, 0.07)

    wrist = pinch.landmarks[LandmarkIndex.WRIST]
    for frame, angle in enumerate((0.25, 0.52, 0.87, 1.2, 0.73, 0.3, -0.4), start=1):
        points = []
        for point in pinch.landmarks:
            y, z = (point.y - wrist.y) * _ASPECT, point.z - wrist.z
            new_y = wrist.y + (y * cos(angle) - z * sin(angle)) / _ASPECT
            new_z = wrist.z + y * sin(angle) + z * cos(angle)
            points.append(Landmark3D(point.x, new_y, new_z))
        tilted = replace(pinch, landmarks=tuple(points))
        assert pinch_ratio(tilted, _ASPECT) == pytest.approx(pinch_ratio(pinch, _ASPECT))
        assert tracker.update(tilted, 0.07 + frame / 30, image_aspect=_ASPECT) == (
            *target[:2],
            True,
        )


def test_fast_sweep_begins_quickly_and_brakes_without_drifting() -> None:
    tracker = CursorTracker()
    for frame in range(61):
        time = frame / 60
        progress = min(1.0, max(0.0, (time - 0.3) / 0.3))
        cursor = tracker.update(
            _hand(Gesture.OPEN_PALM, x=0.5 - 0.085 * progress, scale=0.12),
            time,
            image_aspect=_ASPECT,
        )
        assert cursor is not None
        if frame == 21:
            assert (cursor[0] - 0.5) * 1920 >= 40
        elif frame == 36:
            stopped_at = cursor[0]
    assert cursor is not None
    assert abs(cursor[0] - stopped_at) * 1920 < 4


def test_aim_only_moves_without_pinching_and_reanchor_waits_for_a_new_open() -> None:
    tracker = CursorTracker()
    opened = _hand(Gesture.OPEN_PALM)
    pinch = _hand(Gesture.PINCH)
    assert not _held(tracker, opened, 0)
    assert not _held(tracker, pinch, 0.03)
    assert _held(tracker, pinch, 0.07)
    pointer = tracker.update(pinch, 0.08, image_aspect=_ASPECT, aim_only=True)
    moved = tracker.update(_hand(Gesture.PINCH, x=0.47), 0.11, image_aspect=_ASPECT, aim_only=True)
    assert pointer and moved and moved[0] > pointer[0] and not moved[2]
    assert not _held(tracker, pinch, 0.15)
    assert not _held(tracker, pinch, 0.20)

    tracker.place_pointer(1.2, 0.37)
    assert tracker.update(pinch, 0.21, image_aspect=_ASPECT) == (1.0, 0.37, False)
    assert not _held(tracker, pinch, 0.26)
    assert not _held(tracker, opened, 0.30)
    assert not _held(tracker, pinch, 0.34)
    assert _held(tracker, pinch, 0.38)


def test_custom_pinch_thresholds_use_the_same_ratio_as_calibration() -> None:
    opened = _hand(Gesture.OPEN_PALM)
    points = list(opened.landmarks)
    thumb_tip = points[LandmarkIndex.THUMB_TIP]
    index_tip = points[LandmarkIndex.INDEX_TIP]
    points[LandmarkIndex.THUMB_TIP] = replace(
        thumb_tip, x=index_tip.x - 0.060, y=index_tip.y, z=index_tip.z
    )
    nearly_closed = replace(opened, landmarks=tuple(points))

    assert pinch_ratio(nearly_closed, _ASPECT) == pytest.approx(0.30)
    default = CursorTracker()
    custom = CursorTracker(recognition=RecognitionConfig(pinch_enter_threshold=0.32))
    for tracker in (default, custom):
        assert not _held(tracker, opened, 0)
        assert not _held(tracker, nearly_closed, 0.04)
    assert not _held(default, nearly_closed, 0.08)
    assert _held(custom, nearly_closed, 0.08)


@pytest.mark.parametrize(
    ("scale", "anchor_frames", "travel"),
    [(0.085, 7, 0.009), (0.12, 7, 0.009), (0.185, 5, 0.013875)],
)
def test_slow_drag_preserves_its_anchor_and_nominal_gain(
    scale: float, anchor_frames: int, travel: float
) -> None:
    tracker = CursorTracker(SmoothingConfig(enabled=False))
    opened, pinch = _hand(Gesture.OPEN_PALM, scale=scale), _hand(Gesture.PINCH, scale=scale)
    assert not _held(tracker, opened, 0)
    assert not _held(tracker, pinch, 0.04)
    assert _held(tracker, pinch, 0.08)
    for frame in range(1, 10):
        x = 0.5 + frame * 0.001 * scale / 0.12
        dragged = tracker.update(
            _hand(Gesture.PINCH, x=x, scale=scale), 0.08 + frame * 0.1, image_aspect=_ASPECT
        )
        assert dragged is not None and dragged[2]
        if frame <= anchor_frames:
            assert dragged[0] == pytest.approx(0.5)
    assert dragged is not None
    assert dragged[0] == pytest.approx(0.5 - travel, abs=0.0001)


def test_aim_correction_repositions_without_reseeding_motion_or_pinch() -> None:
    tracker = CursorTracker(SmoothingConfig(enabled=False))
    assert not tracker.correct_aim(0.7, 0.35)
    tracker.place_pointer(0.5, 0.5)
    assert not tracker.correct_aim(0.7, 0.35)
    tracker.update(_hand(Gesture.OPEN_PALM, scale=0.12), 0.1, image_aspect=_ASPECT)
    with pytest.raises(ValueError, match="finite"):
        tracker.correct_aim(float("nan"), 0.35)
    assert tracker.correct_aim(1.2, 0.35)
    moved = tracker.update(_hand(Gesture.OPEN_PALM, x=0.501, scale=0.12), 0.2, image_aspect=_ASPECT)
    assert moved is not None
    assert moved[:2] == pytest.approx((0.999, 0.35), abs=0.00001)

    pinch = _hand(Gesture.PINCH, x=0.501, scale=0.12)
    assert tracker.update(pinch, 0.24, image_aspect=_ASPECT) == moved
    assert not tracker.correct_aim(0.7, 0.35)
    assert tracker.update(pinch, 0.28, image_aspect=_ASPECT) == (*moved[:2], True)
    assert not tracker.correct_aim(0.7, 0.35)
    assert tracker.update(None, 0.32) is None
    assert not tracker.correct_aim(0.7, 0.35)


@pytest.mark.parametrize("fps", [30, 60])
def test_distance_boost_preserves_desk_response_and_extends_far_reach(fps: int) -> None:
    distances = []
    for palm_scale in (0.055, 0.060, 0.085, 0.12, 0.185):
        tracker = CursorTracker()
        for frame in range(fps + 1):
            time = frame / fps
            progress = min(1.0, time / 0.36) * palm_scale / 0.12
            hand = _hand(
                Gesture.OPEN_PALM,
                x=0.5 - progress * 0.065,
                y=0.575 + progress * 0.025,
                scale=palm_scale,
            )
            cursor = tracker.update(hand, time, image_aspect=_ASPECT)
        assert cursor is not None
        distances.append(hypot((cursor[0] - 0.5) * 1920, (cursor[1] - 0.5) * 1080))
    nominal = distances[3]
    assert 400 < nominal < 470
    assert distances[2] == pytest.approx(nominal, rel=0.08)
    assert 750 < distances[4] < 850
    assert 0.73 * nominal < distances[0] <= distances[1] <= nominal


@pytest.mark.parametrize("pinhole", [False, True])
def test_off_center_depth_change_stays_put_and_reacquisition_does_not_jump(
    pinhole: bool,
) -> None:
    tracker = CursorTracker()
    first = tracker.update(
        _hand(Gesture.OPEN_PALM, x=0.66, y=0.60, scale=0.165), 0, image_aspect=_ASPECT
    )
    assert first is not None
    rng = Random(42)
    for frame in range(1, 121):
        time = frame / 60
        scale = 0.165 - min(1, time / 1.2) * 0.075
        ratio = scale / 0.165 if pinhole else 1.0
        hand = _hand(Gesture.OPEN_PALM, x=0.5 + 0.16 * ratio, y=0.5 + 0.10 * ratio, scale=scale)
        if pinhole:
            points = list(hand.landmarks)
            wrist = points[LandmarkIndex.WRIST]
            points[LandmarkIndex.WRIST] = replace(
                wrist, x=wrist.x + rng.gauss(0, 0.001), y=wrist.y + rng.gauss(0, 0.001) / _ASPECT
            )
            hand = replace(hand, landmarks=tuple(points))
        cursor = tracker.update(hand, time, image_aspect=_ASPECT)
        assert cursor is not None
        tolerance = 3 if pinhole else 1
        assert hypot((cursor[0] - first[0]) * 1920, (cursor[1] - first[1]) * 1080) < tolerance
    assert cursor is not None
    assert tracker.update(None, 2.02) is None
    reacquired = _hand(Gesture.OPEN_PALM, x=0.47, y=0.52, scale=0.185)
    assert tracker.update(reacquired, 2.05, image_aspect=_ASPECT) == cursor


def test_degenerate_palm_span_does_not_amplify_fine_aim() -> None:
    tracker = CursorTracker(SmoothingConfig(enabled=False))
    start = _hand(Gesture.OPEN_PALM, scale=0.12)
    first = tracker.update(start, 0, image_aspect=_ASPECT)
    assert first is not None
    hand = _hand(Gesture.OPEN_PALM, x=0.502, scale=0.12)
    points = list(hand.landmarks)
    points[LandmarkIndex.PINKY_MCP] = points[LandmarkIndex.INDEX_MCP]
    result = tracker.update(replace(hand, landmarks=tuple(points)), 0.1, image_aspect=_ASPECT)
    assert result is not None
    assert first[0] - result[0] == pytest.approx(0.002)


@pytest.mark.parametrize("seed", [42, 7, 955])
def test_whole_hand_shake_stays_bounded_at_long_range(seed: int) -> None:
    tracker = CursorTracker()
    hand = _hand(Gesture.OPEN_PALM, scale=0.055)
    first = tracker.update(hand, 0, image_aspect=_ASPECT)
    assert first is not None
    rng = Random(seed)
    for frame in range(1, 241):
        dx, dy = rng.gauss(0, 0.0025), rng.gauss(0, 0.0025) / _ASPECT
        points = tuple(replace(point, x=point.x + dx, y=point.y + dy) for point in hand.landmarks)
        cursor = tracker.update(replace(hand, landmarks=points), frame / 60, image_aspect=_ASPECT)
        assert cursor is not None
        assert hypot((cursor[0] - first[0]) * 1920, (cursor[1] - first[1]) * 1080) < 15
