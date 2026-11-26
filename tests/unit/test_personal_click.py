from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from pinch_pilot import calibrate_click, cursor_runner, runner
from pinch_pilot.click_calibration import DEFAULT_CLICK_PROFILE, ClickProfile, TapCalibration
from pinch_pilot.core.config import AppConfig
from pinch_pilot.core.types import (
    FrameContext,
    Handedness,
    HandFrame,
    HandLandmarks,
    Landmark3D,
)
from pinch_pilot.dwell_click import DwellClick
from pinch_pilot.vision import CameraFrame


def feed_plateaus(session: TapCalibration, poses: list[float], start: float = 0.0) -> float:
    for value in poses:
        for i in range(9):
            session.observe(value + (i % 3 - 1) * 0.003, start, "one")
            start += 0.033
    return start


def test_five_taps_fit_only_after_last_release(tmp_path: Path) -> None:
    session = TapCalibration()
    session.start()
    time = feed_plateaus(session, [0.72, 0.31, 0.8, 0.35, 0.75, 0.32, 0.74, 0.33, 0.78, 0.34])
    assert len(session.contacts) == 5 and session.profile is None
    feed_plateaus(session, [0.71], time)
    profile = session.profile
    assert isinstance(profile, ClickProfile)
    assert 0.36 < profile.enter < profile.exit < 0.71
    path = tmp_path / "recordings" / "click.json"
    profile.save(path)
    assert ClickProfile.load(path) == profile


def test_overlapping_ranges_preserve_previous_profile_and_retry() -> None:
    session = TapCalibration()
    session.start()
    # The fingers gradually separate further on each tap, crossing earlier open samples.
    feed_plateaus(session, [0.6, 0.2, 0.85, 0.42, 1.02, 0.58, 1.04, 0.61, 1.08, 0.62, 1.05])
    assert "overlap" in session.error and session.profile is None
    session.start()
    assert not session.openings and not session.contacts and not session.error


def test_one_frame_or_changed_track_cannot_complete_a_tap() -> None:
    session = TapCalibration()
    session.start()
    now = feed_plateaus(session, [0.8])
    session.observe(0.15, now, "one")
    session.observe(0.15, now + 1, "one")
    session.observe(None, now + 1.03, None)
    session.observe(0.15, now + 1.06, "two")
    assert not session.contacts and session.error


def test_nearly_touching_pose_cannot_autofill_calibration() -> None:
    session = TapCalibration()
    session.start()
    feed_plateaus(session, [0.35, 0.31] * 6)
    assert len(session.openings) == 1 and session.contacts == []


def test_failed_save_preserves_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "profile.json"
    previous = ClickProfile(0.3, 0.45)
    previous.save(path)

    def cannot_replace(source: Path, destination: Path) -> None:
        raise OSError("locked")

    monkeypatch.setattr(Path, "replace", cannot_replace)
    with pytest.raises(OSError, match="locked"):
        ClickProfile(0.35, 0.48).save(path)
    assert ClickProfile.load(path) == previous and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "content",
    [
        '{"version": true, "enter": 0.1, "exit": 0.3}',
        '{"version": 1, "enter": true, "exit": 1.1}',
        '{"version": 1, "enter": 0.1, "exit": NaN}',
    ],
)
def test_invalid_profile_rejected(tmp_path: Path, content: str) -> None:
    path = tmp_path / "profile.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        ClickProfile.load(path)


def test_dwell_clicks_once_and_requires_sustained_move_to_rearm() -> None:
    dwell = DwellClick()
    a, b = (0.5, 0.5), (0.56, 0.49)
    assert not dwell.update(a, 0.0, "one")
    assert not any(dwell.update(a, i * 0.1, "one") for i in range(1, 5))
    assert dwell.progress == pytest.approx(0.5)
    assert sum(dwell.update((a[0] + 0.002, a[1]), i * 0.1, "one") for i in range(5, 15)) == 1
    assert dwell.latched
    assert not dwell.update(b, 1.5, "one")  # single outlier
    assert not dwell.update(a, 1.6, "one")
    assert not dwell.update(None, 1.7, None)
    assert not any(dwell.update(a, i * 0.1, "two") for i in range(18, 40))
    assert dwell.latched
    assert sum(dwell.update(b, i * 0.1, "two") for i in range(40, 62)) == 1


@pytest.mark.parametrize("break_kind", ["time", "hand", "absence", "move"])
def test_dwell_cannot_pool_separate_fixations(break_kind: str) -> None:
    dwell = DwellClick()
    target = (0.4, 0.6)
    for i in range(8):
        assert not dwell.update(target, i * 0.1, "one")
    now = 0.8
    identity = "one"
    if break_kind == "time":
        now += 1
    elif break_kind == "hand":
        identity = "two"
    elif break_kind == "absence":
        dwell.update(None, now - 0.05, None)
    else:
        target = (0.48, 0.6)
    assert not dwell.update(target, now, identity)
    assert dwell.progress == 0


def test_cli_restores_profile_and_forwards_selected_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    personal = ClickProfile(0.31, 0.49)
    personal.save(DEFAULT_CLICK_PROFILE)
    fake = Mock(return_value=0)
    monkeypatch.setattr(cursor_runner, "run_cursor", fake)
    assert runner.main(["--click-mode", "dwell"]) == 0
    assert fake.call_args.kwargs["click_mode"] == "dwell"
    assert fake.call_args.args[0].recognition == personal.apply(AppConfig().recognition)
    assert runner.main([]) == 0
    assert fake.call_args.kwargs["click_mode"] == "pinch"


def test_guided_calibration_saves_only_completed_taps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = DEFAULT_CLICK_PROFILE
    previous = ClickProfile(0.32, 0.4)
    previous.save(path)
    poses = [0.75] + [0.22, 0.75] * 5
    camera, detector = Mock(), Mock()
    index = 0

    def read() -> CameraFrame:
        nonlocal index
        context = FrameContext(index, index * 0.04, 160, 120)
        index += 1
        assert index < 150, "calibration must finish after all five taps"
        return CameraFrame(np.zeros((120, 160, 3), dtype=np.uint8), context)

    def detect(image: object, context: FrameContext) -> HandFrame:
        ratio = poses[min(context.frame_id // 9, len(poses) - 1)]
        point = Landmark3D(0.45, 0.5, 0)
        points = [point] * 21
        points[9] = replace(point, x=point.x + 0.2)
        points[8] = replace(point, x=point.x + ratio * 0.2)
        return HandFrame(context, (HandLandmarks("hand", tuple(points)),))

    camera.read.side_effect = read
    detector.detect.side_effect = detect
    monkeypatch.setattr(calibrate_click, "_vision_resources", Mock(return_value=(detector, camera)))
    for name in ("imshow", "namedWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: 27)
    assert runner.main(["--calibrate-click"]) == 1
    assert ClickProfile.load(path) == previous
    index = 0
    monkeypatch.setattr(cv2, "waitKey", lambda delay: 32 if index == 1 else -1)
    assert runner.main(["--calibrate-click"]) == 0
    assert ClickProfile.load(path) != previous


@pytest.mark.parametrize("complete", [True, False])
def test_calibrate_and_run_only_starts_after_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, complete: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    calibration = Mock(return_value=complete)
    cursor = Mock(return_value=1)
    monkeypatch.setattr(calibrate_click, "run_click_calibration", calibration)
    monkeypatch.setattr(cursor_runner, "run_cursor", cursor)
    assert runner.main(["--calibrate-click-and-run"]) == (0 if complete else 1)
    assert calibration.called and cursor.called == complete


def test_brief_nearby_same_hand_dropout_repeats_only_interrupted_tap() -> None:
    session = TapCalibration()
    session.start()
    now = 0.0

    def hold(distance: float, hand_id: str) -> None:
        nonlocal now
        for _ in range(7):
            session.observe(
                distance,
                now,
                hand_id,
                handedness=Handedness.RIGHT,
                wrist=(0.50 if hand_id == "first" else 0.52, 0.40),
            )
            now += 0.033

    for distance in (0.8, 0.2, 0.8, 0.2, 0.8, 0.2):
        hold(distance, "first")
    assert len(session.contacts) == 3 and session.wants_open
    session.observe(None, now, None)
    now += 0.066
    hold(0.2, "second")
    assert not session.error and session.reopening
    assert len(session.contacts) == 2 and len(session.openings) == 3
    hold(0.8, "second")
    assert not session.reopening and not session.wants_open
    for distance in (0.2, 0.8) * 3:
        hold(distance, "second")
    assert session.profile is not None and len(session.contacts) == 5


@pytest.mark.parametrize(
    ("handedness", "gap", "x"),
    [
        (Handedness.LEFT, 0.15, 0.52),
        (Handedness.UNKNOWN, 0.15, 0.52),
        (Handedness.RIGHT, 0.60, 0.52),
        (Handedness.RIGHT, 0.15, 0.70),
    ],
)
def test_uncertain_reacquisition_requires_restart(
    handedness: Handedness, gap: float, x: float
) -> None:
    session = TapCalibration()
    session.start()
    session.observe(0.8, 0, "old", wrist=(0.5, 0.4), handedness=Handedness.RIGHT)
    session.observe(None, 0.03, None)
    session.observe(0.8, gap, "new", wrist=(x, 0.4), handedness=handedness)
    assert session.error and not session.profile
