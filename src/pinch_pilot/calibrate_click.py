"""Guided webcam capture for the personal click profile. No mouse input is emitted."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path
from typing import cast

import cv2

from .click_calibration import PinchProfile, TapCalibration
from .core.config import AppConfig
from .core.types import Handedness, HandLandmarks, LandmarkIndex
from .runner import _cleanup, _vision_resources
from .vision.image import Image

WINDOW = "Pinch Pilot - Calibrate click"
LOGGER = logging.getLogger(__name__)


def _prompt(session: TapCalibration, visible: bool) -> tuple[str, str]:
    middle = session.fingertip is LandmarkIndex.MIDDLE_TIP
    finger, other = ("middle", "index") if middle else ("index", "middle")
    label = ("Scroll (middle)" if middle else "Click (index)") if session.dual else "Tap"
    if session.profile is not None:
        return (
            "Both pinches captured" if session.dual else "Five taps captured"
        ), "Saving shortly. Press Esc to cancel."
    if session.error:
        return "Try again", session.error
    if not session.started:
        if session.dual:
            return (
                "Calibrate click and scroll",
                "Three index pinches, then three middle pinches. Press Space.",
            )
        return "Calibrate your click", "Separate thumb and index finger, then press Space to start."
    if not visible:
        return "Show your hand", "Keep your wrist and fingertips in view."
    if session.reopening:
        return "Hand found again", "Separate your fingertips and hold to continue."
    if not session.openings:
        return f"{label} - Starting position", "Spread your fingers comfortably and hold."
    if session.wants_open:
        return (
            f"{label} {len(session.contacts)} of {session.tap_count} - Release",
            "Separate your fingertips and hold.",
        )
    title = f"{label} {len(session.contacts) + 1} of {session.tap_count} - Touch"
    if session.ambiguous:
        return title, f"Keep your {other} finger away. Touch only thumb and {finger}."
    return title, f"Touch thumb to {finger} and hold."


def _render(image: Image, hand: HandLandmarks | None, session: TapCalibration) -> Image:
    height, width = image.shape[:2]
    preview_height = max(1, round(height * min(640 / width, 400 / height)))
    preview_width = max(1, round(width * min(640 / width, 400 / height)))
    preview = cv2.flip(cv2.resize(image, (preview_width, preview_height)), 1)
    if hand is not None:
        for index in (LandmarkIndex.THUMB_TIP, session.fingertip):
            p = hand.landmarks[index]
            pixel = (
                round((1 - min(max(p.x, 0), 1)) * (preview_width - 1)),
                round(min(max(p.y, 0), 1) * (preview_height - 1)),
            )
            cv2.circle(preview, pixel, 6, (100, 220, 255), 2, cv2.LINE_AA)
    left = (640 - preview_width) // 2
    preview = cv2.copyMakeBorder(
        preview, 0, 120, left, 640 - preview_width - left, cv2.BORDER_CONSTANT, value=(32, 32, 32)
    )
    title, guidance = _prompt(session, hand is not None)
    keys = "Enter: save now     Esc: cancel" if session.profile else "Space: restart     Esc: exit"
    for y, label, scale in (
        (29, title, 0.72),
        (57, guidance, 0.54),
        (107, keys, 0.46),
    ):
        cv2.putText(
            preview,
            label,
            (16, preview_height + y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
    y = preview_height + 76
    cv2.line(preview, (16, y), (624, y), (75, 75, 75), 4)
    if session.progress:
        cv2.line(preview, (16, y), (16 + round(608 * session.progress), y), (100, 220, 255), 4)
    return cast(Image, preview)


def run_click_calibration(
    config: AppConfig,
    *,
    model_path: Path,
    profile_path: Path,
    camera_width: int,
    camera_height: int,
    latest_frame: bool,
    dual: bool = False,
) -> bool:
    from .cursor_tracking import pinch_ratio

    session = TapCalibration(dual=dual)
    window = "Pinch Pilot - Calibrate pinches" if dual else WINDOW
    finished_s: float | None = None
    with ExitStack() as resources:
        detector, camera = _vision_resources(
            resources, config, model_path, camera_width, camera_height, latest_frame
        )
        camera.open()
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        resources.callback(_cleanup, "click calibration window", cv2.destroyAllWindows)
        while True:
            captured = camera.read()
            context = captured.context
            frame = detector.detect(captured.image, context)
            hand = frame.hands[0] if frame.hands else None
            if hand is None:
                session.observe(None, context.timestamp_s, None)
            else:
                aspect = context.image_height / context.image_width
                wrist = hand.landmarks[LandmarkIndex.WRIST]
                index_distance = pinch_ratio(hand, aspect)
                middle_distance = (
                    pinch_ratio(hand, aspect, LandmarkIndex.MIDDLE_TIP) if dual else None
                )
                measuring_index = session.fingertip is LandmarkIndex.INDEX_TIP
                session.observe(
                    index_distance if measuring_index else middle_distance,
                    context.timestamp_s,
                    hand.hand_id,
                    other_distance=middle_distance if measuring_index else index_distance,
                    wrist=(wrist.x, wrist.y * aspect),
                    handedness=hand.handedness if hand.confidence >= 0.7 else Handedness.UNKNOWN,
                )
            if session.profile is not None and finished_s is None:
                finished_s = context.timestamp_s
            cv2.imshow(window, _render(captured.image, hand, session))
            key = cv2.waitKey(1) & 0xFF
            try:
                visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                visible = False
            if key in (27, ord("q")) or not visible:
                return False
            if finished_s is not None:
                if context.timestamp_s - finished_s >= 1.2 or key in (13, 32):
                    assert session.profile is not None
                    if dual:
                        assert session.index_profile is not None
                        PinchProfile(session.index_profile, session.profile).save(profile_path)
                    else:
                        session.profile.save(profile_path)
                    LOGGER.info("Saved pinch calibration to %s", profile_path)
                    return True
            elif key == 32:
                session.start()
