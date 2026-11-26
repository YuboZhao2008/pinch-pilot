"""Synthetic hand geometry for headless desktop integration tests."""

from pinch_pilot.core.types import Gesture, HandLandmarks, Landmark3D


def source_hand(
    gesture: Gesture, *, x: float = 0.5, y: float = 0.8, hand_id: str = "test-hand"
) -> HandLandmarks:
    """Anatomical chains projected into a 640x480 source, with a 0.2-width palm."""
    points = [(0.0, 0.0, 0.0), (-0.5, -0.2, 0), (-0.8, -0.4, 0), (-1.1, -0.6, 0), (-1.4, -0.8, 0)]
    for index, offset in enumerate((-0.4, 0, 0.35, 0.65)):
        extended = index == 0 or gesture is Gesture.OPEN_PALM
        points.extend(
            [
                (offset, -1, 0),
                (offset, -1.4, 0),
                (offset, -1.7 if extended else -1.1, 0 if extended else -0.1),
                (offset, -2 if extended else -0.85, 0 if extended else -0.15),
            ]
        )
    if gesture is Gesture.PINCH:
        tip = points[8]
        points[4] = (tip[0] + 0.08, tip[1], tip[2])
    if gesture is Gesture.UNKNOWN:
        points = [(0, 0, 0)] * 21
    return HandLandmarks(
        hand_id, tuple(Landmark3D(x + a * 0.2, y + b * 0.2 / 0.75, c * 0.2) for a, b, c in points)
    )
