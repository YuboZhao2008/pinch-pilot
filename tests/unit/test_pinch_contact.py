from math import hypot

import pytest

from pinch_pilot.core.config import RecognitionConfig
from pinch_pilot.core.types import HandLandmarks, Landmark3D
from pinch_pilot.core.types import LandmarkIndex as L
from pinch_pilot.cursor_tracking import CursorTracker


class Fingers:
    def __init__(self, fps: int = 30) -> None:
        self.tracker = CursorTracker(
            recognition=RecognitionConfig(pinch_enter_threshold=0.35, pinch_exit_threshold=0.59)
        )
        self.frame = 0
        self.fps = fps

    def sample(self, xy: float, depth: float = 0.0) -> bool:
        p = [Landmark3D(0.5, 0.5)] * 21
        p[L.MIDDLE_MCP] = Landmark3D(0.5, 0.4)
        p[L.THUMB_TIP] = Landmark3D(0.5 + 0.1 * xy, 0.5, 0.1 * depth)
        state = self.tracker.update(HandLandmarks("one", tuple(p)), self.frame / self.fps)
        self.frame += 1
        assert state is not None
        return state[2]

    def hold(self) -> None:
        assert not self.sample(0.8)
        for _ in range(5):
            down = self.sample(0.16)
        assert down


@pytest.mark.parametrize("fps", [25, 30, 60])
def test_bumpy_entry_two_contacts_separated_by_one_borderline_frame(fps: int) -> None:
    f = Fingers(fps)
    assert not f.sample(0.8)
    assert not f.sample(0.33)
    assert not f.sample(0.37)
    assert f.sample(0.33)
    assert f.sample(0.18)
    assert not f.sample(0.80)


def test_one_contact_followed_by_borderline_hover_never_presses() -> None:
    f = Fingers()
    assert not f.sample(0.80)
    assert not f.sample(0.30)
    assert not any(f.sample(0.37) for _ in range(20))
    assert not f.sample(0.30)


@pytest.mark.parametrize("fps", [25, 30, 60])
def test_depth_spike_while_fingertips_still_overlap_does_not_drop_hold(fps: int) -> None:
    f = Fingers(fps)
    f.hold()
    assert hypot(0.16, 0.65) > 0.59
    assert f.sample(0.16, 0.65)
    assert f.sample(0.17, 0.60)
    assert f.sample(0.16, 0.04)
    assert not f.sample(0.75)


@pytest.mark.parametrize("fps", [25, 30, 60])
def test_real_separation_towards_the_camera_still_releases_promptly(fps: int) -> None:
    f = Fingers(fps)
    f.hold()
    states = [f.sample(0.16, 0.60) for _ in range(round(0.2 * fps))]
    first_up = states.index(False)
    assert first_up / fps <= 0.10
    assert not any(states[first_up:])


@pytest.mark.parametrize("fps", [8, 25, 60])
def test_two_firm_samples_register_a_short_tap_and_one_does_not(fps: int) -> None:
    f = Fingers(fps)
    assert not f.sample(0.8)
    assert not f.sample(0.18)
    assert not f.sample(0.8)
    assert not f.sample(0.18)
    assert f.sample(0.18)
    assert not f.sample(0.8)
