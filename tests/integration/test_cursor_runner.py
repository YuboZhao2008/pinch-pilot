"""Exercise the desktop runtime without touching a native window, camera, or mouse."""

import json
from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from pinch_pilot import (
    cursor_runner,
    cursor_tracking,
    hold_indicator,
    runner,
    vision,
    windows_mouse,
)
from pinch_pilot.core.config import AppConfig, RecognitionConfig, SmoothingConfig
from pinch_pilot.core.performance import PerformanceMonitor
from pinch_pilot.core.types import FrameContext, Gesture, HandFrame, HandLandmarks
from pinch_pilot.vision import CameraFrame
from pinch_pilot.vision.image import Image

from .hand_fixtures import source_hand


def test_cli_defaults_to_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    received: dict[str, object] = {}

    def fake_run(config: AppConfig, **kwargs: object) -> int:
        received.update(kwargs)
        return 3

    monkeypatch.setattr(cursor_runner, "run_cursor", fake_run)
    assert runner.main(["--headless", "--max-frames", "3", "--camera-width", "800"]) == 0
    assert received["headless"] and received["max_frames"] == 3
    assert received["camera_width"] == 800
    assert received["button_assist"] is False
    assert runner.main(["--button-assist"]) == 0
    assert received["button_assist"] is True
    assert runner.main(["--no-button-assist"]) == 0
    assert received["button_assist"] is False


@pytest.mark.parametrize(
    "stop", ["limit", "escape", "close", "read_error", "preview_error", "headless"]
)
def test_live_cursor_loop(monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    calls: list[str] = []
    hand = source_hand(Gesture.OPEN_PALM)
    hands = [(hand,), (), (hand,), (hand,)]

    class Camera:
        count = 0

        def __init__(self, **kwargs: object) -> None:
            pass

        def open(self) -> None:
            calls.append("open")

        def read(self, *, timeout_s: float | None = None) -> CameraFrame:
            assert (timeout_s is None) == (stop == "headless")
            if stop == "read_error" and self.count == 1:
                raise RuntimeError("capture failed")
            context = FrameContext(self.count, self.count / 30, 8, 6)
            self.count += 1
            return CameraFrame(np.zeros((6, 8, 3), dtype=np.uint8), context)

        def close(self) -> None:
            calls.append("camera closed")

    class Detector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def detect(self, image: object, context: FrameContext) -> HandFrame:
            return HandFrame(context, hands[context.frame_id])

        def close(self) -> None:
            calls.append("detector closed")

    class Tracker:
        def __init__(
            self, smoothing: SmoothingConfig, recognition: RecognitionConfig, *, sensitivity: float
        ) -> None:
            assert sensitivity == 3.0
            assert smoothing.enabled

        def update(
            self,
            observed: HandLandmarks | None,
            timestamp_s: float,
            *,
            image_aspect: float,
            aim_only: bool,
        ) -> tuple[float, float, bool] | None:
            assert image_aspect == 0.75
            assert not aim_only
            index = round(timestamp_s * 30)
            assert hands[index] == (() if observed is None else (observed,))
            calls.append("track")
            return (0.2, 0.7, True) if observed else None

    class Indicator:
        def __init__(self) -> None:
            assert stop != "headless"

        def show(self, pressed: bool) -> None:
            assert pressed == (calls[-1] == "hold")

        def close(self) -> None:
            pass

    class Mouse:
        def __init__(self) -> None:
            assert stop != "headless"

        def update(self, x: float, y: float, pressed: bool) -> None:
            assert (x, y, pressed) == (0.2, 0.7, True)
            calls.append("hold")

        def release(self) -> None:
            calls.append("release")

        def emergency_stop_requested(self) -> bool:
            return stop == "escape" and "hold" in calls

    def capture_preview(*args: object, **kwargs: object) -> bool:
        calls.append("preview")
        if stop == "preview_error":
            raise RuntimeError("preview failed")
        return stop != "close"

    def record_window(name: str) -> Callable[..., None]:
        def event(*args: object) -> None:
            assert stop != "headless"
            calls.append(name)

        return event

    monkeypatch.setattr(vision, "MediaPipeHandDetector", Detector)
    monkeypatch.setattr(vision, "OpenCVCamera", Camera)
    monkeypatch.setattr(cursor_tracking, "CursorTracker", Tracker)
    monkeypatch.setattr(hold_indicator, "HoldIndicator", Indicator)
    monkeypatch.setattr(windows_mouse, "WindowsMouse", Mouse)
    monkeypatch.setattr(cursor_runner, "_preview", capture_preview)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda name, prop: 1)
    monkeypatch.setattr(cv2, "namedWindow", record_window("window"))
    monkeypatch.setattr(cv2, "destroyWindow", record_window("window closed"))

    if stop.endswith("error"):
        with pytest.raises(RuntimeError, match="failed"):
            cursor_runner.run_cursor(AppConfig(), max_frames=3, button_assist=False)
    else:
        result = cursor_runner.run_cursor(
            AppConfig(), max_frames=3, headless=stop == "headless", button_assist=False
        )
        assert result == {"limit": 3, "escape": 1, "close": 1, "headless": 3}[stop]

    if stop == "headless":
        assert calls == ["open", "track", "track", "track", "camera closed", "detector closed"]
    else:
        assert calls[-4:] == ["release", "window closed", "camera closed", "detector closed"]
        assert calls.count("hold") == (2 if stop == "limit" else 1)
        if stop == "limit":
            first = calls.index("hold")
            assert calls[first : first + 7] == [
                "hold",
                "preview",
                "track",
                "release",
                "preview",
                "track",
                "hold",
            ]


@pytest.mark.parametrize("stop", ["stale", "escape", "startup-escape"])
def test_frame_wait_fails_closed_before_native_capture_teardown(
    monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """Use the real latest slot and Windows input state, but mock all native resources."""
    entered_stall = Event()
    allow_capture_return = Event()
    capture_released = Event()
    mouse_pressed = Event()
    mouse_released = Event()
    escape = Event()
    preview_closed = Event()
    native_flags: list[int] = []
    errors: list[BaseException] = []
    counts: list[int] = []

    class Capture:
        count = 0

        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, value: float) -> bool:
            return True

        def get(self, prop: int) -> float:
            return 0.0

        def getBackendName(self) -> str:
            return "controlled test"

        def read(self) -> tuple[bool, Image]:
            self.count += 1
            if self.count > 1 or stop == "startup-escape":
                entered_stall.set()
                assert allow_capture_return.wait(4)
            return True, np.zeros((6, 8, 3), dtype=np.uint8)

        def release(self) -> None:
            capture_released.set()

    class Detector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def detect(self, image: object, context: FrameContext) -> HandFrame:
            return HandFrame(context, (source_hand(Gesture.OPEN_PALM),))

        def close(self) -> None:
            pass

    native_mouse = Mock()
    native_mouse.GetAsyncKeyState.side_effect = lambda key: 0x8000 if escape.is_set() else 0

    def send(count: int, packet: object, size: int) -> int:
        # The WindowsMouse adapter constructs native packets; no actual DLL is loaded.
        flags = packet.contents.payload.mouse.dwFlags  # type: ignore[attr-defined]
        native_flags.append(flags)
        if flags & 0x0002:
            mouse_pressed.set()
        if flags & 0x0004:
            mouse_released.set()
        return 1

    native_mouse.SendInput.side_effect = send
    monkeypatch.setattr(windows_mouse, "_load_user32", lambda: native_mouse)
    monkeypatch.setattr(cv2, "VideoCapture", lambda index: Capture())
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: preview_closed.set())
    monkeypatch.setattr(vision, "MediaPipeHandDetector", Detector)
    monkeypatch.setattr(hold_indicator, "HoldIndicator", Mock)
    monkeypatch.setattr(cursor_runner, "_preview", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        cursor_tracking.CursorTracker, "update", lambda *args, **kwargs: (0.2, 0.7, True)
    )
    monkeypatch.setattr(cursor_runner, "_STALE_FRAME_WAIT_S", 0.08 if stop == "stale" else 5.0)
    monkeypatch.setattr(cursor_runner, "_FIRST_FRAME_WAIT_S", 5.0)
    performance = PerformanceMonitor(warmup_frames=0)

    def run() -> None:
        try:
            counts.append(
                cursor_runner.run_cursor(AppConfig(), button_assist=False, performance=performance)
            )
        except BaseException as error:
            errors.append(error)

    worker = Thread(target=run, daemon=True)
    worker.start()
    try:
        assert entered_stall.wait(2)
        if stop != "startup-escape":
            assert mouse_pressed.wait(2)
        if stop in ("escape", "startup-escape"):
            escape.set()
        if stop != "startup-escape":
            assert mouse_released.wait(2), "held input must release while native read is blocked"
        assert preview_closed.wait(2), "Escape or a stale frame must end the interaction"
        assert not capture_released.is_set()
        assert worker.is_alive(), "USB teardown is still independently waiting"
    finally:
        # Supply a late frame. The stopped loop must not act on it, even though teardown can finish.
        allow_capture_return.set()
        worker.join(2)
    assert not worker.is_alive()
    assert not errors
    assert capture_released.is_set()
    expected_count = 0 if stop == "startup-escape" else 1
    assert counts == [expected_count]
    assert performance.report()["retained_frames"] == expected_count
    assert performance.report()["failed_frames"] == 0
    assert [flag & 0x0006 for flag in native_flags] == (
        [] if stop == "startup-escape" else [0x0002, 0x0004]
    )


def test_desktop_capture_discards_frame_returned_after_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    camera = Mock()
    mouse = Mock()
    mouse.emergency_stop_requested.return_value = False
    clock = iter((0.0, 0.3))
    monkeypatch.setattr(cursor_runner, "monotonic", lambda: next(clock))
    camera.read.return_value = CameraFrame(
        np.zeros((6, 8, 3), dtype=np.uint8), FrameContext(0, 0, 8, 6)
    )
    assert cursor_runner._wait_for_interactive_frame(camera, mouse, 0.25) is None
    camera.read.assert_called_once_with(timeout_s=cursor_runner._CAPTURE_POLL_S)


def test_preview_tracks_raw_mirrored_wrist(monkeypatch: pytest.MonkeyPatch) -> None:
    hand = source_hand(Gesture.OPEN_PALM, x=0.2, y=0.7)
    context = FrameContext(0, 0, 200, 100)
    captured = CameraFrame(np.zeros((100, 200, 3), dtype=np.uint8), context)
    captured.image[96, 4] = (34, 56, 78)
    rendered: list[Image] = []
    monkeypatch.setattr(cv2, "imshow", lambda name, image: rendered.append(image))
    monkeypatch.setattr(cv2, "pollKey", lambda: 27, raising=False)
    assert not cursor_runner._preview(
        captured, HandFrame(context, (hand,)), (0.97, 0.3, False), False
    )
    image = rendered[0]
    np.testing.assert_array_equal(image[96, 195], [34, 56, 78])
    assert image[69, 159 + 9, 1] > 100
    assert not np.any(image[69, 40])


@pytest.mark.parametrize("mode", ["pinch", "dwell"])
@pytest.mark.parametrize("calibrated", [False, True])
def test_middle_pinch_parks_pointer_until_release(
    monkeypatch: pytest.MonkeyPatch, mode: str, calibrated: bool
) -> None:
    from dataclasses import replace

    from pinch_pilot.core.types import LandmarkIndex as L

    def middle(y: float) -> HandLandmarks:
        h = source_hand(Gesture.OPEN_PALM, y=y)
        points = list(h.landmarks)
        tip = points[L.MIDDLE_TIP]
        # The loose contact (0.43 palms) only qualifies with the personalized settings.
        points[L.THUMB_TIP] = replace(tip, x=tip.x + (0.086 if calibrated else 0.0))
        return replace(h, landmarks=tuple(points))

    opened = source_hand(Gesture.OPEN_PALM)
    index_pinch = source_hand(Gesture.PINCH)
    hands = (
        [opened] * 4
        + [middle(0.50)] * 5
        + [middle(0.50 + i * 0.008) for i in range(24)]
        + [middle(0.69)] * 40
        + [opened] * 7
        + [index_pinch] * 4
        + [opened]
    )
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    mouse, indicator, camera, detector = Mock(), Mock(), Mock(), Mock()
    camera.read.side_effect = [
        CameraFrame(image, FrameContext(i, i / 30, 80, 60)) for i in range(len(hands))
    ]
    detector.detect.side_effect = lambda image, ctx: HandFrame(ctx, (hands[ctx.frame_id],))
    mouse.emergency_stop_requested.return_value = False
    monkeypatch.setattr(windows_mouse, "WindowsMouse", lambda: mouse)
    monkeypatch.setattr(hold_indicator, "HoldIndicator", lambda: indicator)
    monkeypatch.setattr(cursor_runner, "_vision_resources", lambda *args: (detector, camera))
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: None)
    monkeypatch.setattr(cursor_runner, "_window_visible", lambda: True)
    preview = Mock(return_value=True)
    monkeypatch.setattr(cursor_runner, "_preview", preview)

    assert cursor_runner.run_cursor(
        AppConfig(),
        max_frames=len(hands),
        click_mode=mode,
        button_assist=False,
        scroll_enter=0.46 if calibrated else 0.36,
        scroll_exit=0.66 if calibrated else 0.52,
    ) == len(hands)
    assert mouse.scroll.call_count > 0
    assert all(call.args[0] < 0 for call in mouse.scroll.call_args_list)
    frames = [call.args[2] for call in preview.call_args_list]
    assert frames[3] is not None
    assert all(point is None for point in frames[4:73])
    resumed = next(point for point in frames[73:] if point is not None)
    assert resumed == frames[3]
    assert any(c.args[2] for c in mouse.update.call_args_list) == (mode == "pinch")
    assert indicator.show_scroll.called
    assert all(c.args[-2] == (i % 2 == 0) for i, c in enumerate(preview.call_args_list))


def test_preview_reach_keys_adjust_and_clamp_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = FrameContext(0, 0, 8, 6)
    camera = CameraFrame(np.zeros((6, 8, 3), dtype=np.uint8), ctx)
    frame = HandFrame(ctx, ())
    tracker = cursor_tracking.CursorTracker(sensitivity=5.75)
    keys = iter(["+", "=", "-", "_", "-", "-"])
    monkeypatch.setattr(cv2, "pollKey", lambda: ord(next(keys)), raising=False)
    monkeypatch.setattr(cursor_runner, "_window_visible", lambda: True)
    for expected in [6, 6, 5.5, 5]:
        assert cursor_runner._preview(camera, frame, None, False, render=False, tracker=tracker)
        assert tracker.sensitivity == expected
    tracker.sensitivity = 1.2
    for _ in range(2):
        assert cursor_runner._preview(camera, frame, None, False, render=False, tracker=tracker)
        assert tracker.sensitivity == 1


def test_assisted_click_lands_on_small_button(monkeypatch: pytest.MonkeyPatch) -> None:
    from pinch_pilot import button_lookup

    # A stationary wrist lies five pixels left of this button.
    hand = source_hand(Gesture.OPEN_PALM)
    tracker = cursor_tracking.CursorTracker()
    tracker.place_pointer(0.495, 0.5)
    lookup, camera, detector, mouse = Mock(), Mock(), Mock(), Mock()
    lookup.size = (1001, 801)
    lookup.query.return_value = ((500, 390, 520, 410),)
    mouse.emergency_stop_requested.return_value = False
    poses = [hand] * 8 + [source_hand(Gesture.PINCH)] * 4 + [hand] * 2
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    camera.read.side_effect = [
        CameraFrame(image, FrameContext(i, i / 30, 80, 60)) for i in range(len(poses))
    ]
    detector.detect.side_effect = lambda image, ctx: HandFrame(ctx, (poses[ctx.frame_id],))
    monkeypatch.setattr(cursor_tracking, "CursorTracker", lambda *a, **kw: tracker)
    monkeypatch.setattr(button_lookup, "ButtonLookup", lambda: lookup)
    monkeypatch.setattr(windows_mouse, "WindowsMouse", lambda: mouse)
    monkeypatch.setattr(hold_indicator, "HoldIndicator", Mock)
    monkeypatch.setattr(cursor_runner, "_vision_resources", lambda *args: (detector, camera))
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: None)
    monkeypatch.setattr(cursor_runner, "_window_visible", lambda: True)
    monkeypatch.setattr(cursor_runner, "_preview", Mock(return_value=True))
    assert cursor_runner.run_cursor(AppConfig(), max_frames=len(poses), button_assist=True) == len(
        poses
    )
    down = [call.args for call in mouse.update.call_args_list if call.args[2]]
    assert down and all(x == pytest.approx(0.504) and y == pytest.approx(0.5) for x, y, _ in down)
    assert mouse.update.call_args.args == pytest.approx((0.504, 0.5, False))
    lookup.close.assert_called_once()


def test_cli_has_no_drawing_mode() -> None:
    with pytest.raises(SystemExit) as result:
        runner.main(["--drawing-mode"])
    assert result.value.code == 2


def test_cli_help_and_validation(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as help_exit:
        runner.main(["--help"])
    assert help_exit.value.code == 0
    assert "--model" in capsys.readouterr().out
    for args in (
        ["--headless"],
        ["--max-frames", "0"],
        ["--camera-width", "0"],
        ["--camera-height", "-1"],
    ):
        with pytest.raises(SystemExit) as error:
            runner.main(args)
        assert error.value.code == 2


def test_cli_reports_startup_failure(tmp_path: Path) -> None:
    assert runner.main(["--config", str(tmp_path / "missing.toml")]) == 1


@pytest.mark.parametrize(
    ("options", "expected"), [([], None), (["--diagnostics"], True), (["--no-diagnostics"], False)]
)
def test_cli_forwards_capture_and_diagnostic_options(
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected: bool | None,
) -> None:
    received: dict[str, object] = {}

    def fake_run(config: AppConfig, **kwargs: object) -> int:
        received.update(kwargs)
        return 3

    monkeypatch.setattr(cursor_runner, "run_cursor", fake_run)
    assert (
        runner.main(
            [
                "--headless",
                "--max-frames",
                "3",
                "--camera-width",
                "800",
                "--camera-height",
                "600",
                "--synchronous-camera",
                *options,
            ]
        )
        == 0
    )
    assert received["diagnostics"] is expected
    assert received["camera_width"] == 800 and received["camera_height"] == 600
    assert received["latest_frame"] is False
    assert received["headless"] is True and received["max_frames"] == 3
    assert received["performance"] is None


@pytest.mark.parametrize("custom_model", [False, True])
def test_cli_forwards_profile_warmup_and_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_model: bool
) -> None:
    path = tmp_path / "profiles" / "run.json"
    model_path = (
        tmp_path / "sensitive-owner-profile" / "sensitive-model-name.task"
        if custom_model
        else Path("models/hand_landmarker.task")
    )
    model_args = ["--model", str(model_path)] if custom_model else []

    def fake_run(config: AppConfig, **kwargs: object) -> int:
        assert kwargs["model_path"] == model_path
        monitor = kwargs["performance"]
        assert isinstance(monitor, PerformanceMonitor)
        assert monitor.warmup_frames == 2
        assert kwargs["latest_frame"] is True
        for _ in range(3):
            with monitor.frame():
                pass
        return 3

    monkeypatch.setattr(cursor_runner, "run_cursor", fake_run)
    assert runner.main(["--profile", str(path), "--profile-warmup", "2", *model_args]) == 0
    report_text = path.read_text(encoding="utf-8")
    assert "sensitive-owner-profile" not in report_text
    assert "sensitive-model-name.task" not in report_text
    report = json.loads(report_text)
    expected_model = "custom-model" if custom_model else "models/hand_landmarker.task"
    assert report["environment"]["model"] == expected_model
    assert report["retained_frames"] == 1
    assert report["warmup_frames"] == 2
    assert report["environment"]["config"]["smoothing"]["adaptive"] is True
