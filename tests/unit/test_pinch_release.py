import pytest

from pinch_pilot.core.config import RecognitionConfig
from pinch_pilot.core.types import HandLandmarks, Landmark3D, LandmarkIndex
from pinch_pilot.cursor_tracking import CursorTracker


def sample(gap: float, x: float = 0.5) -> HandLandmarks:
    # All lengths are in image-width units. Palm length is 0.1.
    points = [Landmark3D(x, 0.5)] * 21
    points[LandmarkIndex.MIDDLE_MCP] = Landmark3D(x, 0.4)
    points[LandmarkIndex.INDEX_MCP] = Landmark3D(x - 0.05, 0.4)
    points[LandmarkIndex.PINKY_MCP] = Landmark3D(x + 0.05, 0.4)
    points[LandmarkIndex.THUMB_TIP] = Landmark3D(x + gap * 0.1, 0.5)
    return HandLandmarks("one", tuple(points))


def tracker() -> CursorTracker:
    return CursorTracker(
        recognition=RecognitionConfig(pinch_enter_threshold=0.35, pinch_exit_threshold=0.59)
    )


@pytest.mark.parametrize("fps", [20, 30, 60])
@pytest.mark.parametrize("contact,opened", [(0.13, 0.31), (0.26, 0.40), (0.34, 0.44)])
def test_natural_release_and_retap_with_a_wide_calibrated_gap(
    fps: int, contact: float, opened: float
) -> None:
    control = tracker()
    gaps = [0.8] * 3 + [contact] * 5 + [opened] * 8 + [contact] * 5 + [0.8]
    held = []
    for i, gap in enumerate(gaps):
        p = control.update(sample(gap), i / fps)
        assert p is not None
        held.append(p[2])
    assert held[7]
    assert not any(held[9:16])  # released within two camera observations, stays released
    assert held[-2] and not held[-1]
    assert (
        sum(down and not before for before, down in zip([False] + held[:-1], held, strict=True))
        == 2
    )


def test_moderate_one_frame_gap_during_drag_does_not_drop_or_move_target_on_release() -> None:
    control = tracker()
    observations = [
        (0.80, 0.5),
        (0.18, 0.5),
        (0.18, 0.5),
        (0.18, 0.5),
        (0.18, 0.56),
        (0.43, 0.56),
        (0.18, 0.56),
        (0.18, 0.58),
        (0.42, 0.58),
        (0.43, 0.61),
    ]
    result = [control.update(sample(gap, x), i / 30) for i, (gap, x) in enumerate(observations)]
    assert all(p is not None and p[2] for p in result[2:-1])
    assert result[-1] is not None and result[-2] is not None
    assert result[-1] == (*result[-2][:2], False)


def test_slow_opening_releases_before_fingers_are_fully_apart() -> None:
    control = tracker()
    gaps = [0.75, 0.16, 0.16, 0.16, 0.18, 0.22, 0.26, 0.30, 0.31, 0.29, 0.27, 0.30]
    states = [control.update(sample(gap), i / 30) for i, gap in enumerate(gaps)]
    assert all(p is not None and p[2] for p in states[2:8])
    assert all(p is not None and not p[2] for p in states[8:])


def test_single_erroneous_tight_contact_does_not_shorten_hold() -> None:
    control = tracker()
    gaps = [0.80, 0.34, 0.34, 0.34, 0.05, 0.34, 0.33, 0.34, 0.33, 0.34]
    states = [control.update(sample(gap), i / 30) for i, gap in enumerate(gaps)]
    assert all(p is not None and p[2] for p in states[2:])
