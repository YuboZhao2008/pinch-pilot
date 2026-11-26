"""Dwell-to-click intent on normalized desktop positions."""

from math import dist, isfinite


class DwellClick:
    """Fire once per stationary target. Moving away unlocks the next target."""

    duration_s = 0.8
    radius = 0.008
    rearm_distance = 0.018
    rearm_time_s = 0.10
    max_gap_s = 0.25

    def __init__(self) -> None:
        self.progress = 0.0
        self._anchor: tuple[float, float] | None = None
        self._clicked_at: tuple[float, float] | None = None
        self._since = 0.0
        self._last_time: float | None = None
        self._away_since: float | None = None
        self._hand_id: str | None = None

    @property
    def latched(self) -> bool:
        return self._clicked_at is not None

    def update(
        self, position: tuple[float, float] | None, timestamp_s: float, hand_id: str | None
    ) -> bool:
        if not isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if position is not None and not all(0 <= v <= 1 for v in position):
            raise ValueError("desktop fractions must be between zero and one")
        continuous = (
            self._last_time is not None
            and 0 <= timestamp_s - self._last_time <= self.max_gap_s
            and hand_id == self._hand_id
        )
        self._last_time, self._hand_id = timestamp_s, hand_id
        if not continuous or position is None or hand_id is None:
            self._anchor = None
            self._away_since = None
            self.progress = 0.0
        if position is None or hand_id is None:
            return False
        if self._clicked_at is not None:
            if dist(position, self._clicked_at) <= self.rearm_distance:
                self._away_since = None
                return False
            if self._away_since is None:
                self._away_since = timestamp_s
            if timestamp_s - self._away_since < self.rearm_time_s:
                return False
            self._clicked_at = None
            self._away_since = None
        if self._anchor is None or dist(position, self._anchor) > self.radius:
            self._anchor, self._since = position, timestamp_s
        self.progress = min(1.0, (timestamp_s - self._since) / self.duration_s)
        if self.progress < 1.0:
            return False
        self._clicked_at = position
        self._anchor = None
        return True
