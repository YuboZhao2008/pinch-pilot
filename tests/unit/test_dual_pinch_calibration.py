"""Dual calibration, atomic persistence, and legacy click-profile precedence."""

import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from pinch_pilot import calibrate_click, cursor_runner, runner
from pinch_pilot.click_calibration import (
    DEFAULT_CLICK_PROFILE,
    DEFAULT_PINCH_PROFILE,
    ClickProfile,
    PinchProfile,
    TapCalibration,
)
from pinch_pilot.core.types import (
    FrameContext,
    HandFrame,
    HandLandmarks,
    Landmark3D,
    LandmarkIndex,
)
from pinch_pilot.vision import CameraFrame


def test_wrong_or_ambiguous_finger_cannot_train_either_pose() -> None:
    session = TapCalibration(dual=True)
    session.start()
    now = 0.0

    def hold(target: float, other: float) -> None:
        nonlocal now
        for _ in range(8):
            session.observe(target, now, "user", other_distance=other)
            now += 0.03

    for fingertip, target in [(LandmarkIndex.INDEX_TIP, 0.18), (LandmarkIndex.MIDDLE_TIP, 0.32)]:
        assert session.fingertip == fingertip
        hold(0.88, 0.88)
        for _ in range(3):
            hold(target, target - 0.03)
            assert session.ambiguous and not session.wants_open
            hold(target, target + 0.02)
            assert session.ambiguous and not session.wants_open
            hold(target, 0.88)
            assert session.wants_open
            hold(0.88, 0.88)
    assert session.index_profile is not None and session.profile is not None
    assert session.index_profile.enter < session.profile.enter


@pytest.mark.parametrize("source", ["dual", "legacy", "broken-dual", "broken-legacy"])
def test_cli_combines_only_valid_profiles(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    legacy = ClickProfile(0.21, 0.32)
    paired = PinchProfile(ClickProfile(0.25, 0.36), ClickProfile(0.35, 0.52))
    legacy.save(DEFAULT_CLICK_PROFILE)
    paired.save(DEFAULT_PINCH_PROFILE)
    if source == "broken-dual":
        DEFAULT_PINCH_PROFILE.write_text(
            '{"version": 1, "index": {"enter": 0.2,"exit": 0.4},"middle": null}'
        )
    if source == "broken-legacy":
        DEFAULT_CLICK_PROFILE.write_text("invalid")
    os.utime(DEFAULT_PINCH_PROFILE, (1000, 1000))
    os.utime(DEFAULT_CLICK_PROFILE, (1100, 1100) if source == "legacy" else (500, 500))
    cursor = Mock(return_value=0)
    monkeypatch.setattr(cursor_runner, "run_cursor", cursor)
    assert runner.main([]) == 0
    config = cursor.call_args.args[0]
    expected = legacy if source in {"legacy", "broken-dual"} else paired.index
    assert config.recognition.pinch_enter_threshold == expected.enter
    assert config.recognition.pinch_exit_threshold == expected.exit
    if source == "broken-dual":
        assert "scroll_enter" not in cursor.call_args.kwargs
        assert "scroll_exit" not in cursor.call_args.kwargs
    else:
        assert cursor.call_args.kwargs["scroll_enter"] == paired.middle.enter
        assert cursor.call_args.kwargs["scroll_exit"] == paired.middle.exit


@pytest.mark.parametrize("cancel", [False, True])
def test_guided_dual_calibration_only_commits_after_both_fingers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    legacy = ClickProfile(0.31, 0.43)
    old_pair = PinchProfile(legacy, ClickProfile(0.28, 0.41))
    legacy.save(DEFAULT_CLICK_PROFILE)
    old_pair.save(DEFAULT_PINCH_PROFILE)
    legacy_bytes = DEFAULT_CLICK_PROFILE.read_bytes()
    pair_bytes = DEFAULT_PINCH_PROFILE.read_bytes()
    open_hand = (0.86, 0.91)
    poses = (
        [open_hand]
        + [(0.17, 0.79), open_hand] * 3
        + [open_hand] * 2
        + [(0.78, 0.31), open_hand] * 3
    )
    sequence = [pose for pose in poses for _ in range(9)]
    index = 0

    def read() -> CameraFrame:
        nonlocal index
        context = FrameContext(index, index * 0.04, 120, 80)
        index += 1
        assert index < len(sequence) + 40
        return CameraFrame(np.zeros((80, 120, 3), dtype=np.uint8), context)

    def detect(image: object, context: FrameContext) -> HandFrame:
        distances = sequence[min(context.frame_id, len(sequence) - 1)]
        point = Landmark3D(0.45, 0.5, 0)
        points = [point] * 21
        points[LandmarkIndex.MIDDLE_MCP] = replace(point, x=point.x + 0.2)
        for tip, distance in zip(
            (LandmarkIndex.INDEX_TIP, LandmarkIndex.MIDDLE_TIP), distances, strict=True
        ):
            points[tip] = replace(point, z=distance * 0.2)
        return HandFrame(context, (HandLandmarks("one", tuple(points)),))

    camera, detector = Mock(), Mock()
    camera.read.side_effect = read
    detector.detect.side_effect = detect
    monkeypatch.setattr(calibrate_click, "_vision_resources", Mock(return_value=(detector, camera)))
    for name in ("imshow", "namedWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)

    def key(delay: int) -> int:
        if index == 1:
            return 32
        return 27 if cancel and index == 77 else -1

    monkeypatch.setattr(cv2, "waitKey", key)
    cursor = Mock(return_value=0)
    monkeypatch.setattr(cursor_runner, "run_cursor", cursor)
    assert runner.main(["--calibrate-pinches-and-run"]) == int(cancel)
    assert DEFAULT_CLICK_PROFILE.read_bytes() == legacy_bytes
    if cancel:
        assert DEFAULT_PINCH_PROFILE.read_bytes() == pair_bytes and not cursor.called
    else:
        profile = PinchProfile.load(DEFAULT_PINCH_PROFILE)
        assert profile != old_pair and profile.index.enter < profile.middle.enter
        assert cursor.call_args.kwargs["scroll_enter"] == profile.middle.enter
        assert cursor.call_args.args[0].recognition.pinch_enter_threshold == profile.index.enter
