"""Camera loop for desktop aiming, clicking, dragging, and middle-pinch scrolling."""

from __future__ import annotations

import logging
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import cv2

from .core.config import AppConfig
from .core.performance import PerformanceMonitor
from .core.types import HandFrame, LandmarkIndex
from .runner import _cleanup, _validate_stream, _vision_resources
from .vision import CameraFrame, CameraReadTimeout, draw_hand_frame

if TYPE_CHECKING:
    from .cursor_tracking import CursorTracker
    from .vision import OpenCVCamera
    from .windows_mouse import WindowsMouse

LOGGER = logging.getLogger(__name__)
WINDOW = "Pinch Pilot - Desktop Cursor"
_PREVIEW_INTERVAL_S = 1 / 15
_CAPTURE_POLL_S = 0.02
_FIRST_FRAME_WAIT_S = 2.0
_STALE_FRAME_WAIT_S = 0.25


def _window_visible() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False  # HighGUI may already have discarded the native window.


def _close_preview() -> None:
    if _window_visible():
        cv2.destroyWindow(WINDOW)


def _preview(
    captured: CameraFrame,
    frame: HandFrame,
    pointer: tuple[float, float, bool] | None,
    diagnostics: bool,
    scroll_status: str = "",
    dwell_progress: float | None = None,
    render: bool = True,
    dwell_latched: bool = False,
    *,
    tracker: CursorTracker | None = None,
) -> bool:
    if render:
        image = captured.image
        if diagnostics:
            draw_hand_frame(image, frame)
        preview = cv2.flip(image, 1)
        status = "Show your hand" if not frame.hands else "Ready"
        if pointer is not None and frame.hands:
            wrist = frame.hands[0].landmarks[LandmarkIndex.WRIST]
            width, height = frame.context.image_width, frame.context.image_height
            center = (
                round((1 - min(max(wrist.x, 0), 1)) * (width - 1)),
                round(min(max(wrist.y, 0), 1) * (height - 1)),
            )
            color = (60, 170, 255) if pointer[2] else (90, 230, 130)
            cv2.circle(preview, center, 9, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.circle(preview, center, 9, color, 2, cv2.LINE_AA)
            status = "Left button held" if pointer[2] else "Moving cursor"
        if scroll_status:
            status = scroll_status
        elif dwell_latched:
            status = "Clicked | Move away to click again"
        elif dwell_progress is not None and dwell_progress > 0:
            status = f"Dwell click: {round(100 * dwell_progress)}%"
        click = "Dwell: click" if dwell_progress is not None else "Index pinch: click"
        reach = f" | +/- Reach {tracker.sensitivity:g}x" if tracker is not None else ""
        for y, label in (
            (24, status),
            (48, f"{click} | Middle pinch: scroll{reach} | Esc: quit"),
        ):
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(preview, label, (10, y), font, 0.55, (0, 0, 0), 3)
            cv2.putText(preview, label, (10, y), font, 0.55, (255, 255, 255), 1)
        cv2.imshow(WINDOW, preview)
    poll_key = getattr(cv2, "pollKey", None)
    key = (poll_key() if callable(poll_key) else cv2.waitKey(1)) & 0xFF
    if tracker is not None:
        if key in (ord("+"), ord("=")):
            tracker.sensitivity = min(6.0, tracker.sensitivity + 0.5)
        elif key in (ord("-"), ord("_")):
            tracker.sensitivity = max(1.0, tracker.sensitivity - 0.5)
    return key not in (27, ord("q")) and _window_visible()


def _wait_for_interactive_frame(
    camera: OpenCVCamera, mouse: WindowsMouse, deadline: float
) -> CameraFrame | None:
    """Poll Escape while the capture thread owns and may block inside USB read."""
    while not mouse.emergency_stop_requested():
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        try:
            frame = camera.read(timeout_s=min(_CAPTURE_POLL_S, remaining))
        except CameraReadTimeout:
            continue
        # A frame arriving after the deadline cannot re-arm or press the mouse.
        if monotonic() < deadline:
            return frame
        break
    else:
        return None
    LOGGER.warning("Camera frames timed out; stopping desktop input")
    return None


def run_cursor(
    config: AppConfig,
    *,
    model_path: str | Path = "models/hand_landmarker.task",
    max_frames: int | None = None,
    headless: bool = False,
    performance: PerformanceMonitor | None = None,
    camera_width: int = 640,
    camera_height: int = 480,
    latest_frame: bool = True,
    diagnostics: bool | None = None,
    sensitivity: float = 3.0,
    click_mode: str = "pinch",
    button_assist: bool = False,
    scroll_enter: float = 0.36,
    scroll_exit: float = 0.52,
) -> int:
    """Track wrists and control the mouse. Headless runs skip all desktop effects."""
    _validate_stream(max_frames, headless, camera_width, camera_height)
    if click_mode not in ("pinch", "dwell"):
        raise ValueError("click mode must be pinch or dwell")
    from .cursor_tracking import CursorTracker
    from .pinch_scroll import PinchScroll

    tracker = CursorTracker(config.smoothing, config.recognition, sensitivity=sensitivity)
    dwell = None
    if click_mode == "dwell" and not headless:
        from .dwell_click import DwellClick

        dwell = DwellClick()

    scroll = PinchScroll(enter=scroll_enter, exit=scroll_exit)
    scroll_level = 0
    last_wheel_s = float("-inf")
    button_held = False
    last_preview_s = float("-inf")
    diagnostics = config.debug if diagnostics is None else diagnostics
    with ExitStack() as resources:
        detector, camera = _vision_resources(
            resources, config, model_path, camera_width, camera_height, latest_frame
        )
        aim = None
        indicator = None
        mouse = None
        if not headless:
            from .hold_indicator import HoldIndicator
            from .windows_mouse import WindowsMouse

            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            resources.callback(_cleanup, "cursor preview", _close_preview)
            indicator = HoldIndicator()
            resources.callback(indicator.close)
            mouse = WindowsMouse()
            if button_assist:
                from .button_aim import ButtonAim
                from .button_lookup import ButtonLookup

                try:
                    lookup = ButtonLookup()
                except OSError as error:
                    LOGGER.warning("Button lookup unavailable: %s", error)
                else:
                    resources.callback(lookup.close)
                    aim = ButtonAim(lookup)
            # Release before waiting for lookup or camera shutdown, even on errors.
            resources.callback(mouse.release)
        camera.open()
        deadline = monotonic() + _FIRST_FRAME_WAIT_S
        count = 0
        while max_frames is None or count < max_frames:
            with performance.frame() if performance is not None else nullcontext():
                with performance.stage("capture") if performance is not None else nullcontext():
                    captured = (
                        _wait_for_interactive_frame(camera, mouse, deadline)
                        if mouse is not None and latest_frame
                        else camera.read()
                    )
                if captured is None:
                    if performance is not None:
                        performance.discard_frame()
                    # The input callback runs before waiting on native camera teardown.
                    break
                deadline = monotonic() + _STALE_FRAME_WAIT_S
                with performance.stage("detection") if performance is not None else nullcontext():
                    frame = detector.detect(captured.image, captured.context)
                hand = frame.hands[0] if len(frame.hands) == 1 else None
                hand_id = hand.hand_id if hand is not None else None
                now = frame.context.timestamp_s
                action = scroll.update(frame, button_held)
                # A missing observation parks the pointer and discards any pending click.
                pointer = tracker.update(
                    None if action.captured else hand,
                    now,
                    image_aspect=frame.context.image_height / frame.context.image_width,
                    aim_only=click_mode == "dwell",
                )
                if aim is not None:
                    if pointer is None or hand_id is None or pointer[2] or button_held:
                        aim.reset()
                    else:
                        correction = aim.correction(*pointer[:2], now, hand_id)
                        if correction is not None and tracker.correct_aim(*correction):
                            pointer = *correction, False
                button_held = pointer is not None and pointer[2] and not action.captured
                count += 1
                if mouse is None:
                    continue
                if mouse.emergency_stop_requested() or (count > 1 and not _window_visible()):
                    break
                assert indicator is not None
                with performance.stage("output") if performance is not None else nullcontext():
                    if action.captured:
                        mouse.release()
                        if action.wheel:
                            mouse.scroll(action.wheel)
                            scroll_level = max(-3, min(3, action.wheel // 120))
                            last_wheel_s = now
                        if action.engaged:
                            indicator.show_scroll(scroll_level if now - last_wheel_s < 0.12 else 0)
                        else:
                            indicator.show(False)
                            last_wheel_s = float("-inf")
                        if dwell is not None:
                            dwell.update(None, now, hand_id)
                    else:
                        if pointer is None:
                            mouse.release()
                        else:
                            mouse.update(*pointer)
                        last_wheel_s = float("-inf")
                        if dwell is None:
                            indicator.show(button_held)
                        else:
                            position = pointer[:2] if pointer is not None else None
                            if dwell.update(position, now, hand_id) and position is not None:
                                mouse.update(*position, True)
                                mouse.release()
                            if position is not None and (dwell.progress > 0.02 or dwell.latched):
                                indicator.show_dwell(dwell.progress, dwell.latched)
                            else:
                                indicator.show(False)
                with performance.stage("preview") if performance is not None else nullcontext():
                    render = now - last_preview_s >= _PREVIEW_INTERVAL_S - 1e-9
                    if render:
                        last_preview_s = now
                    if not _preview(
                        captured,
                        frame,
                        None if action.captured else pointer,
                        diagnostics,
                        action.status,
                        dwell.progress if dwell is not None else None,
                        render,
                        dwell.latched if dwell is not None else False,
                        tracker=tracker,
                    ):
                        break
        LOGGER.info("Processed %d cursor frames", count)
        return count
