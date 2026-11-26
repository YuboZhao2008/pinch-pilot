"""Personal pinch calibration in wrist-to-middle-MCP palm lengths."""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, replace
from math import dist, isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from .core.config import RecognitionConfig
from .core.types import Handedness, LandmarkIndex

DEFAULT_CLICK_PROFILE = Path("recordings/click-profile.json")
DEFAULT_PINCH_PROFILE = Path("recordings/pinch-profile.json")


@dataclass(frozen=True, slots=True)
class ClickProfile:
    enter: float
    exit: float

    def __post_init__(self) -> None:
        if any(type(v) not in (int, float) or not isfinite(v) for v in (self.enter, self.exit)):
            raise ValueError("Click thresholds must be finite numbers")
        if not 0 < self.enter < self.exit:
            raise ValueError("Click thresholds must be positive and ordered")

    def apply(self, settings: RecognitionConfig) -> RecognitionConfig:
        return replace(settings, pinch_enter_threshold=self.enter, pinch_exit_threshold=self.exit)

    def save(self, path: Path) -> None:
        _save_profile(path, {"version": 1, "enter": self.enter, "exit": self.exit})

    @classmethod
    def load(cls, path: Path) -> ClickProfile:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(doc, dict)
            or set(doc) != {"version", "enter", "exit"}
            or type(doc["version"]) is not int
            or doc["version"] != 1
        ):
            raise ValueError("Invalid click profile")
        return cls(doc["enter"], doc["exit"])


def _save_profile(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f"{path.name}.", delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(payload, file)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class PinchProfile:
    index: ClickProfile
    middle: ClickProfile

    def save(self, path: Path) -> None:
        _save_profile(
            path,
            {
                "version": 1,
                "index": {"enter": self.index.enter, "exit": self.index.exit},
                "middle": {"enter": self.middle.enter, "exit": self.middle.exit},
            },
        )

    @classmethod
    def load(cls, path: Path) -> PinchProfile:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(doc, dict)
            or set(doc) != {"version", "index", "middle"}
            or type(doc["version"]) is not int
            or doc["version"] != 1
        ):
            raise ValueError("Invalid dual pinch profile")

        def thresholds(value: object) -> ClickProfile:
            if not isinstance(value, dict) or set(value) != {"enter", "exit"}:
                raise ValueError("Invalid pinch thresholds")
            return ClickProfile(value["enter"], value["exit"])

        return cls(thresholds(doc["index"]), thresholds(doc["middle"]))


class TapCalibration:
    """Collect independent touch/release pairs using stable, timed pose samples."""

    sample_time = 0.12

    def __init__(self, *, dual: bool = False) -> None:
        self.dual = dual
        self.tap_count = 3 if dual else 5
        self.reset()

    def reset(self) -> None:
        self.started = False
        self.index_profile: ClickProfile | None = None
        self.openings: list[float] = []
        self.contacts: list[float] = []
        self.profile: ClickProfile | None = None
        self.error = ""
        self.progress = 0.0
        self._samples: deque[tuple[float, float]] = deque()
        self._last_s: float | None = None
        self._hand_id: str | None = None
        self._handedness = Handedness.UNKNOWN
        self._wrist: tuple[float, float] | None = None
        self._missing = False
        self.reopening = False
        self.ambiguous = False

    def start(self) -> None:
        self.reset()
        self.started = True

    @property
    def fingertip(self) -> LandmarkIndex:
        return (
            LandmarkIndex.MIDDLE_TIP if self.index_profile is not None else LandmarkIndex.INDEX_TIP
        )

    @property
    def wants_open(self) -> bool:
        return len(self.openings) == len(self.contacts)

    def observe(
        self,
        distance: float | None,
        timestamp_s: float,
        hand_id: str | None,
        *,
        other_distance: float | None = None,
        wrist: tuple[float, float] | None = None,
        handedness: Handedness = Handedness.UNKNOWN,
    ) -> None:
        if not self.started or self.profile is not None or self.error:
            return
        self.ambiguous = False
        if distance is None or hand_id is None or not isfinite(distance) or distance < 0:
            self._missing = self._hand_id is not None
            self._samples.clear()
            self.progress = 0.0
            return
        gap = timestamp_s - self._last_s if self._last_s is not None else 0.0
        if self._hand_id is not None and (
            self._missing or hand_id != self._hand_id or not 0 <= gap <= 0.25
        ):
            if not (
                0 <= gap <= 0.4
                and handedness is not Handedness.UNKNOWN
                and handedness == self._handedness
                and wrist is not None
                and self._wrist is not None
                and dist(wrist, self._wrist) <= 0.09
            ):
                self.error = "Hand tracking changed. Press Space to try again."
                return
            if self.contacts and self.wants_open:
                # The last contact had no witnessed release. Repeat that tap.
                self.contacts.pop()
            self._samples.clear()
            self.progress = 0.0
            self.reopening = True
        self._last_s, self._hand_id = timestamp_s, hand_id
        self._wrist, self._handedness = wrist, handedness
        self._missing = False
        if self.reopening:
            open_floor = 0.8 * self.openings[-1] if self.openings else 0.35
            if self.contacts:
                open_floor = max(open_floor, self.contacts[-1] + 0.12)
            eligible = distance >= open_floor
        elif self.wants_open and self.contacts:
            closed, previous_open = self.contacts[-1], self.openings[-1]
            eligible = distance >= closed + max(0.12, (previous_open - closed) * 0.70)
        elif not self.wants_open:
            previous_open = self.openings[-1]
            eligible = distance <= previous_open - max(0.12, previous_open * 0.28)
        else:
            eligible = True
        if self.dual:
            if self.wants_open or self.reopening:
                # Every cycle begins and ends in an unpinched pose.
                eligible = (
                    eligible
                    and distance >= 0.35
                    and other_distance is not None
                    and other_distance >= 0.35
                )
            else:
                distinct = other_distance is not None and other_distance - distance >= max(
                    0.09, distance * 0.30
                )
                self.ambiguous = not distinct and (
                    eligible or (other_distance is not None and other_distance < 0.35)
                )
                eligible = eligible and distinct
        if not eligible:
            self._samples.clear()
            self.progress = 0.0
            return

        self._samples.append((timestamp_s, distance))
        # Keep the last sample at/before the window start and all subsequent samples.
        while len(self._samples) > 1 and self._samples[1][0] <= timestamp_s - self.sample_time:
            self._samples.popleft()
        readings = [value for _, value in self._samples]
        center = median(readings)
        stable = max(readings) - min(readings) <= max(0.055, center * 0.12)
        elapsed = timestamp_s - self._samples[0][0]
        self.progress = min(1.0, elapsed / self.sample_time) if stable else 0.0
        if len(readings) < 3 or self.progress < 1.0 - 1e-8:
            return
        self._samples.clear()
        self.progress = 0.0
        if self.reopening:
            self.reopening = False
            if self.openings:
                return  # Already have a witnessed open baseline for the next tap.
        (self.openings if self.wants_open else self.contacts).append(center)
        if len(self.openings) == self.tap_count + 1:
            contact, opened = max(self.contacts), min(self.openings)
            gap = opened - contact
            if gap < max(0.12, opened * 0.18):
                self.error = "Tap ranges overlap. Press Space to try again."
                return
            # Both boundaries lie in the gap observed across ALL taps.
            learned = ClickProfile(contact + min(0.15, 0.25 * gap), contact + min(0.40, 0.65 * gap))
            if self.dual and self.index_profile is None:
                # Continue with the same track, starting independent middle measurements.
                self.index_profile = learned
                self.openings.clear()
                self.contacts.clear()
            else:
                self.profile = learned
