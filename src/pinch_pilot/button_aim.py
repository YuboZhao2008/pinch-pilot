"""A one-time correction for a slow approach to a small desktop control."""

from math import dist
from typing import Protocol

type Rect = tuple[int, int, int, int]
type Point = tuple[int, int]


class NearbyButtons(Protocol):
    @property
    def size(self) -> tuple[int, int]: ...

    def query(self, x: int, y: int) -> tuple[Rect, ...]: ...


def _distance(point: Point, rect: Rect) -> float:
    x, y = point
    left, top, right, bottom = rect
    return dist(point, (min(max(x, left), right - 1), min(max(y, top), bottom - 1)))


def _target(point: Point, rectangles: tuple[Rect, ...]) -> Rect | None:
    ranked = sorted(
        (_distance(point, r), r)
        for r in set(rectangles)
        if 5 <= r[2] - r[0] <= 180
        and 5 <= r[3] - r[1] <= 80
        and min(r[2] - r[0], r[3] - r[1]) <= 44
    )
    if not ranked or ranked[0][0] > 9:
        return None
    distance, nearest = ranked[0]
    if len(ranked) > 1:
        other = ranked[1][0]
        # Keep the hand in control between equally close neighbors.
        if other == 0 or (distance > 0 and other - distance < 4):
            return None
    return nearest


class ButtonAim:
    def __init__(self, lookup: NearbyButtons) -> None:
        self.lookup = lookup
        self.reset()

    def reset(self) -> None:
        self._origin: Point | None = None
        self._since = 0.0
        self._last = 0.0
        self._hand: str | None = None
        self._visited: Rect | None = None

    def correction(
        self, x: float, y: float, now: float, hand_id: str
    ) -> tuple[float, float] | None:
        width, height = self.lookup.size
        if width < 2 or height < 2:
            return None
        point = round(x * (width - 1)), round(y * (height - 1))
        if self._hand != hand_id or not 0 <= now - self._last <= 0.20:
            self.reset()
        self._last, self._hand = now, hand_id
        if self._visited is not None and _distance(point, self._visited) > 14:
            self._visited = None
        if self._origin is None or dist(point, self._origin) > 5:
            self._origin, self._since = point, now
            return None
        rectangles = self.lookup.query(*point)
        if now - self._since < 0.075:
            return None
        target = _target(point, rectangles)
        if target is None or target == self._visited:
            return None
        left, top, right, bottom = target
        inset_x, inset_y = min(4, (right - left - 1) // 2), min(4, (bottom - top - 1) // 2)
        px = min(max(point[0], left + inset_x), right - 1 - inset_x)
        py = min(max(point[1], top + inset_y), bottom - 1 - inset_y)
        if not (0 <= px < width and 0 <= py < height):
            return None
        self._visited = target  # Let the user leave, even very slowly, without being pulled back.
        if (px, py) == point:
            return None
        return px / (width - 1), py / (height - 1)
