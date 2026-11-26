"""Synthetic cursor response at ordinary desk and monitor distance."""

import pytest

from pinch_pilot.core.types import FrameContext, Gesture
from pinch_pilot.cursor_tracking import CursorTracker
from pinch_pilot.training.augmentation import source_observation
from pinch_pilot.training.fixtures import synthetic_samples

_CONTEXT = FrameContext(0, 0, 640, 480)
_ASPECT = _CONTEXT.image_height / _CONTEXT.image_width
_POSE = next(sample for sample in synthetic_samples() if sample.label is Gesture.OPEN_PALM)
_SCREEN_WIDTH = 1920


def _cursor_x(tracker: CursorTracker, travel: float, t: float, scale: float) -> float:
    hand = source_observation(_POSE, _CONTEXT, scale=scale, translation=(0.5 - travel, 0.575))
    result = tracker.update(hand, t, image_aspect=_ASPECT)
    assert result is not None
    return (result[0] - 0.5) * _SCREEN_WIDTH


@pytest.mark.parametrize("scale", [0.18, 0.20])
@pytest.mark.parametrize(("fps", "onset_frames"), [(20, 2), (30, 2), (60, 4)])
def test_desk_sweep_starts_promptly_and_reverses_in_one_frame(
    scale: float, fps: int, onset_frames: int
) -> None:
    tracker = CursorTracker()
    warm = round(0.2 * fps)
    sweep = round(0.3 * fps)
    reversal = warm + sweep
    positions = []
    for frame in range(reversal + sweep + 1):
        progress = min(1.0, max(0.0, (frame - warm) / sweep))
        reverse_progress = max(0.0, (frame - reversal) / sweep)
        travel = 0.070 * progress - 0.060 * reverse_progress
        positions.append(_cursor_x(tracker, travel, frame / fps, scale))

    assert positions[warm + onset_frames] >= 40
    assert 500 < positions[reversal] < 530
    assert positions[reversal + 1] < positions[reversal] - 2
    assert 350 < positions[reversal] - positions[-1] < 385


@pytest.mark.parametrize("scale", [0.18, 0.20])
@pytest.mark.parametrize("fps", [30, 60])
def test_desk_sweep_brakes_within_four_display_pixels(scale: float, fps: int) -> None:
    tracker = CursorTracker()
    warm, sweep = round(0.2 * fps), round(0.3 * fps)
    stop = warm + sweep
    positions = [
        _cursor_x(tracker, 0.070 * min(1.0, max(0.0, (i - warm) / sweep)), i / fps, scale)
        for i in range(fps + 1)
    ]

    assert max(positions[stop:]) - positions[stop] < 4


@pytest.mark.parametrize("scale", [0.12, 0.18, 0.20])
def test_desk_micro_correction_keeps_fine_response(scale: float) -> None:
    tracker = CursorTracker()
    positions = [_cursor_x(tracker, 0.006 * min(1.0, i / 14), i / 30, scale) for i in range(31)]

    assert positions[-1] == pytest.approx(11.52, abs=0.1)
