from dataclasses import replace

import pytest

from pinch_pilot.core.types import FrameContext, Gesture, HandFrame, Landmark3D, LandmarkIndex
from pinch_pilot.scroll_control import ScrollController, ScrollState
from pinch_pilot.training.augmentation import source_observation
from pinch_pilot.training.fixtures import synthetic_samples

_SAMPLES = {sample.label: sample for sample in reversed(synthetic_samples())}


def _frame(
    timestamp: float,
    gesture: Gesture | None = Gesture.TWO_FINGER,
    *,
    offset: float = 0.0,
    scale: float = 0.10,
    track: str = "hand",
    confidence: float = 1.0,
    pinch_gap: float | None = None,
) -> HandFrame:
    context = FrameContext(round(timestamp * 1000), timestamp, 640, 480)
    if gesture is None:
        return HandFrame(context)
    hand = source_observation(
        _SAMPLES[gesture],
        context,
        scale=scale,
        translation=(0.5, 0.55 - offset * scale * context.image_width / context.image_height),
        confidence=confidence,
    )
    if pinch_gap is not None:
        points = list(hand.landmarks)
        index = points[LandmarkIndex.INDEX_TIP]
        points[LandmarkIndex.THUMB_TIP] = Landmark3D(index.x - pinch_gap * scale, index.y, index.z)
        hand = replace(hand, landmarks=tuple(points))
    return HandFrame(context, (replace(hand, hand_id=track),))


def _activate(controller: ScrollController, *, offset: float = 0.0, scale: float = 0.10) -> None:
    for timestamp in (0.0, 0.10, 0.20):
        state = controller.update(_frame(timestamp, scale=scale), False)
        assert state == ScrollState(captured=True)
    activated = controller.update(_frame(0.25, offset=offset, scale=scale), False)
    assert activated == ScrollState(captured=True, level=0)


def test_arming_needs_confident_v_and_captures_neutral_at_activation() -> None:
    controller = ScrollController()
    assert controller.update(_frame(0, confidence=0.5), False) == ScrollState(False)
    assert controller.update(_frame(0.01, Gesture.POINT), False) == ScrollState(False)
    controller.reset()
    _activate(controller, offset=0.75)
    for timestamp in (0.30, 0.40, 0.50, 0.60):
        assert controller.update(_frame(timestamp, offset=0.75), False) == ScrollState(True, 0)


def test_near_center_noise_and_short_excursion_never_emit_detents() -> None:
    controller = ScrollController()
    _activate(controller)
    offsets = (0.18, -0.20, 0.19, -0.05, 0.65, 0.0, -0.70, 0.12)
    for index, offset in enumerate(offsets, 1):
        state = controller.update(_frame(0.25 + 0.05 * index, offset=offset), False)
        assert state == ScrollState(True, 0)


@pytest.mark.parametrize(
    ("offset", "level", "detents"),
    [(0.23, 1, 1), (0.49, 1, 2), (-0.65, -2, -4), (1, 3, 12), (1.25, 3, 12)],
)
@pytest.mark.parametrize("scale", [0.08, 0.16])
def test_palm_scaled_speed_emits_whole_time_paced_detents(
    offset: float, level: int, detents: int, scale: float
) -> None:
    controller = ScrollController()
    _activate(controller, scale=scale)
    for timestamp in (0.30, 0.35):
        state = controller.update(_frame(timestamp, offset=offset, scale=scale), False)
        assert state == ScrollState(True, 0)
    state = controller.update(_frame(0.40, offset=offset, scale=scale), False)
    assert state == ScrollState(True, level)

    delta = 0
    for index in range(1, 41):
        state = controller.update(_frame(0.40 + index / 40, offset=offset, scale=scale), False)
        assert state.level == level
        assert state.wheel_delta % 120 == 0
        assert state.wheel_delta * level >= 0
        delta += state.wheel_delta
    assert delta == detents * 120


def test_braking_drops_partial_detent_before_resuming_same_direction() -> None:
    controller = ScrollController()
    _activate(controller)
    for timestamp in (0.30, 0.40, 0.46):
        assert controller.update(_frame(timestamp, offset=1), False).wheel_delta == 0
    assert controller.update(_frame(0.47), False) == ScrollState(True, 0)
    for timestamp in (0.50, 0.60, 0.66, 0.67):
        assert controller.update(_frame(timestamp, offset=1), False).wheel_delta == 0
    assert controller.update(_frame(0.69, offset=1), False).wheel_delta == 120


def test_recoil_cannot_reverse_until_neutral_pause_and_opposite_dwell() -> None:
    controller = ScrollController()
    _activate(controller)
    for timestamp in (0.30, 0.40):
        assert controller.update(_frame(timestamp, offset=1), False).wheel_delta == 0
    assert controller.update(_frame(0.50, offset=1), False).wheel_delta == 120

    assert controller.update(_frame(0.55), False) == ScrollState(True, 0)
    for timestamp in (0.60, 0.70, 0.80, 0.90, 1.0, 1.10):
        assert controller.update(_frame(timestamp, offset=-1), False) == ScrollState(True, 0)

    for timestamp in (1.20, 1.30, 1.35):
        assert controller.update(_frame(timestamp), False) == ScrollState(True, 0)
    for timestamp in (1.40, 1.50, 1.59):
        assert controller.update(_frame(timestamp, offset=-1), False) == ScrollState(True, 0)
    assert controller.update(_frame(1.60, offset=-1), False) == ScrollState(True, -3)
    assert controller.update(_frame(1.69, offset=-1), False) == ScrollState(True, -3, -120)


@pytest.mark.parametrize(
    "invalid",
    [
        _frame(0.60, None),
        _frame(0.60, Gesture.PINCH),
        _frame(0.60, confidence=0.6),
        _frame(0.60, track="other"),
        _frame(0.70),
    ],
    ids=["lost", "pinch", "low-confidence", "new-track", "frame-gap"],
)
def test_invalid_observation_stops_scroll_immediately(invalid: HandFrame) -> None:
    controller = ScrollController()
    _activate(controller)
    for timestamp in (0.30, 0.40, 0.50):
        state = controller.update(_frame(timestamp, offset=1), False)
    assert state.wheel_delta == 120
    assert controller.update(invalid, False) == ScrollState(True)


@pytest.mark.parametrize("neutral", [Gesture.POINT, Gesture.OPEN_PALM])
def test_rearm_needs_stable_neutral_with_separated_tips(neutral: Gesture) -> None:
    controller = ScrollController()
    _activate(controller)
    assert controller.update(_frame(0.30, None), False) == ScrollState(True)
    for timestamp in (0.40, 0.50, 0.60):
        assert controller.update(_frame(timestamp), False) == ScrollState(True)
    point_near_pinch = _frame(0.65, Gesture.POINT, pinch_gap=0.30)
    assert controller.update(point_near_pinch, False) == ScrollState(True)
    assert controller.update(_frame(0.70, neutral), False) == ScrollState(True)
    assert controller.update(_frame(0.75, neutral, track="replacement"), False) == ScrollState(True)
    assert controller.update(_frame(0.85, neutral, track="replacement"), False) == ScrollState(
        False
    )
    assert controller.update(_frame(0.90), False) == ScrollState(True)


def test_held_mouse_button_has_priority_over_v_candidate() -> None:
    controller = ScrollController()
    for timestamp in (0, 0.10, 0.20, 0.30):
        assert controller.update(_frame(timestamp), True) == ScrollState(False)
    for timestamp in (0.40, 0.50, 0.60):
        assert controller.update(_frame(timestamp), False) == ScrollState(True)
    assert controller.update(_frame(0.65), False) == ScrollState(True, 0)


def test_releasing_an_unarmed_candidate_still_waits_for_cooldown() -> None:
    controller = ScrollController()
    assert controller.update(_frame(0), False) == ScrollState(True)
    assert controller.update(_frame(0.05, Gesture.OPEN_PALM), False) == ScrollState(True)
    assert controller.update(_frame(0.15, Gesture.OPEN_PALM), False) == ScrollState(True)
    assert controller.update(_frame(0.24, Gesture.OPEN_PALM), False) == ScrollState(True)
    assert controller.update(_frame(0.25, Gesture.OPEN_PALM), False) == ScrollState(False)
