"""Pinch Pilot CLI and shared camera resource ownership."""

from __future__ import annotations

import argparse
import json
import logging
import platform
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from .click_calibration import (
    DEFAULT_CLICK_PROFILE,
    DEFAULT_PINCH_PROFILE,
    ClickProfile,
    PinchProfile,
)
from .core.config import AppConfig, load_config
from .core.performance import PerformanceMonitor

if TYPE_CHECKING:
    from .vision import MediaPipeHandDetector, OpenCVCamera

LOGGER = logging.getLogger(__name__)
_DEFAULT_MODEL = Path("models/hand_landmarker.task")


def _cleanup(name: str, action: Callable[[], object]) -> None:
    """Attempt every cleanup without masking the original processing failure."""
    try:
        action()
    except Exception:
        LOGGER.exception("Cleanup failed: %s", name)


def _validate_stream(
    max_frames: int | None, headless: bool, camera_width: int, camera_height: int
) -> None:
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    if headless and max_frames is None:
        raise ValueError("headless mode requires max_frames")
    for name, dimension in (("camera_width", camera_width), ("camera_height", camera_height)):
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise ValueError(f"{name} must be a positive integer")


def _vision_resources(
    resources: ExitStack,
    config: AppConfig,
    model_path: str | Path,
    camera_width: int,
    camera_height: int,
    latest_frame: bool,
) -> tuple[MediaPipeHandDetector, OpenCVCamera]:
    from .vision import MediaPipeHandDetector, OpenCVCamera

    detector = MediaPipeHandDetector(
        model_path, min_detection_confidence=config.camera.min_detection_confidence
    )
    resources.callback(_cleanup, "detector", detector.close)
    camera = OpenCVCamera(
        index=config.camera.index,
        fps=config.camera.target_fps,
        width=camera_width,
        height=camera_height,
        latest_frame=latest_frame,
    )
    resources.callback(_cleanup, "camera", camera.close)
    return detector, camera


def _load_personal_profile[T](path: Path, load: Callable[[Path], T]) -> tuple[T | None, int]:
    try:
        return load(path), path.stat().st_mtime_ns
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as error:
        LOGGER.warning("Could not load %s: %s", path, error)
    return None, 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Move the Windows cursor with your wrist")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--calibrate-click", action="store_true", help="Learn your personal click from five taps"
    )
    parser.add_argument(
        "--click-mode",
        choices=("pinch", "dwell"),
        default="pinch",
        help="Click with a thumb-index pinch or by holding still on a target",
    )
    modes.add_argument(
        "--calibrate-click-and-run",
        action="store_true",
        help="Calibrate five taps, then start the cursor with the saved settings",
    )
    modes.add_argument(
        "--calibrate-pinches-and-run",
        action="store_true",
        help="Learn three index clicks and three middle-finger scroll pinches, then start",
    )
    parser.add_argument(
        "--config", type=Path, help="AppConfig TOML/JSON; otherwise built-in defaults"
    )
    parser.add_argument("--model", type=Path, default=_DEFAULT_MODEL)
    parser.add_argument("--max-frames", type=int, help="Exit after N frames (hardware smoke check)")
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=3.0,
        help="Desktop cursor gain for fast sweeps (1 to 6, default 3)",
    )
    parser.add_argument(
        "--button-assist",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Nudge near misses onto small Windows controls (off by default)",
    )
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--synchronous-camera", action="store_true", help="Disable latest-frame capture"
    )
    diagnostics_options = parser.add_mutually_exclusive_group()
    diagnostics_options.add_argument(
        "--diagnostics",
        action="store_true",
        default=None,
        help="Start with advanced diagnostics (otherwise use config.debug)",
    )
    diagnostics_options.add_argument(
        "--no-diagnostics",
        dest="diagnostics",
        action="store_false",
        help="Start in normal preview mode",
    )
    parser.add_argument(
        "--profile", type=Path, help="Write stage timings as JSON after a successful run"
    )
    parser.add_argument(
        "--profile-warmup", type=int, default=30, help="Exclude initial frames (default 30)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Dry run without windows or desktop input (requires --max-frames)",
    )
    args = parser.parse_args(argv)
    calibrating = (
        args.calibrate_click or args.calibrate_click_and_run or args.calibrate_pinches_and_run
    )
    if calibrating and args.click_mode != "pinch":
        parser.error("--click-mode dwell cannot be used while calibrating pinches")
    if calibrating and (args.headless or args.profile or args.max_frames is not None):
        parser.error(
            "Click calibration needs an interactive session without a frame limit or profile"
        )
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.headless and args.max_frames is None:
        parser.error("--headless requires --max-frames")
    if args.profile_warmup < 0:
        parser.error("--profile-warmup must be nonnegative")
    if args.camera_width < 1 or args.camera_height < 1:
        parser.error("--camera-width and --camera-height must be positive")
    if not 1 <= args.sensitivity <= 6:
        parser.error("--sensitivity must be between 1 and 6")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        config = load_config(args.config) if args.config else AppConfig()
        if config.debug:
            logging.getLogger().setLevel(logging.DEBUG)
        if calibrating:
            from .calibrate_click import run_click_calibration

            saved = run_click_calibration(
                config,
                model_path=args.model,
                profile_path=DEFAULT_PINCH_PROFILE
                if args.calibrate_pinches_and_run
                else DEFAULT_CLICK_PROFILE,
                dual=args.calibrate_pinches_and_run,
                camera_width=args.camera_width,
                camera_height=args.camera_height,
                latest_frame=not args.synchronous_camera,
            )
            if not saved:
                LOGGER.info("Click calibration cancelled")
                return 1
            if args.calibrate_click:
                return 0
        scroll_profile = None
        click, click_time = _load_personal_profile(DEFAULT_CLICK_PROFILE, ClickProfile.load)
        paired, paired_time = _load_personal_profile(DEFAULT_PINCH_PROFILE, PinchProfile.load)
        if paired is not None:
            scroll_profile = paired.middle
            if click is None or (paired_time >= click_time and not args.calibrate_click_and_run):
                click = paired.index
        if click is not None:
            config = replace(config, recognition=click.apply(config.recognition))
        performance = (
            PerformanceMonitor(warmup_frames=args.profile_warmup) if args.profile else None
        )
        from .cursor_runner import run_cursor

        run_stream = partial(
            run_cursor,
            sensitivity=args.sensitivity,
            click_mode=args.click_mode,
            button_assist=args.button_assist,
        )
        if scroll_profile is not None:
            run_stream = partial(
                run_stream, scroll_enter=scroll_profile.enter, scroll_exit=scroll_profile.exit
            )
        run_stream(
            config,
            model_path=args.model,
            max_frames=args.max_frames,
            headless=args.headless,
            performance=performance,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            latest_frame=not args.synchronous_camera,
            diagnostics=args.diagnostics,
        )
        if performance is not None:
            report = performance.report()
            report["environment"] = {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "dependencies": {
                    name: version(name) for name in ("numpy", "opencv-contrib-python", "mediapipe")
                },
                "config": asdict(config),
                "headless": args.headless,
                "mode": "cursor",
                "model": _DEFAULT_MODEL.as_posix()
                if args.model == _DEFAULT_MODEL
                else "custom-model",
            }
            args.profile.parent.mkdir(parents=True, exist_ok=True)
            args.profile.write_text(json.dumps(report, indent=2), encoding="utf-8")
            LOGGER.info(
                "Performance report: %s (%.1f FPS)", args.profile, report["effective_fps"] or 0
            )
    except KeyboardInterrupt:
        LOGGER.info("Interrupted; resources closed")
        return 130
    except Exception as error:
        LOGGER.error("%s", error)
        LOGGER.debug("Application failure", exc_info=True)
        return 1
    return 0
