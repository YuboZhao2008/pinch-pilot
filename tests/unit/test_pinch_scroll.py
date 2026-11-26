from dataclasses import replace

import pytest

from pinch_pilot.core.types import FrameContext, HandFrame, HandLandmarks, Landmark3D
from pinch_pilot.core.types import LandmarkIndex as L
from pinch_pilot.pinch_scroll import PinchScroll, ScrollAction


class Stroke:
    def __init__(self, rate: int = 30, control: PinchScroll | None = None) -> None:
        self.control = control or PinchScroll()
        self.rate = rate
        self.frame_id = 0

    def sample(
        self,
        y: float,
        middle: float = 0.10,
        index: float = 0.9,
        *,
        hand_id: str = "one",
        hands: int = 1,
        held: bool = False,
        palm: float = 0.10,
        middle_depth: float = 0.0,
    ) -> ScrollAction:
        ctx = FrameContext(self.frame_id, self.frame_id / self.rate, 640, 480)
        self.frame_id += 1
        points = [Landmark3D(0.5, y)] * 21
        points[L.MIDDLE_MCP] = Landmark3D(0.5, y - palm / 0.75)
        points[L.MIDDLE_TIP] = Landmark3D(0.5 + middle * palm, y, middle_depth * palm)
        points[L.INDEX_TIP] = Landmark3D(0.5 + index * palm, y)
        h = HandLandmarks(hand_id, tuple(points))
        observations = (h, replace(h, hand_id="extra"))[:hands]
        return self.control.update(HandFrame(ctx, observations), held)

    def engage(self) -> None:
        assert not self.sample(0.5, middle=0.9).captured
        for _ in range(self.rate // 5):
            action = self.sample(0.5)
            assert action.captured and action.wheel == 0
        assert action.engaged


@pytest.mark.parametrize("rate", [15, 30, 60])
def test_distance_sets_wheel_travel_at_different_speeds_and_frame_rates(rate: int) -> None:
    def stroke(seconds: float) -> int:
        trace = Stroke(rate)
        trace.engage()
        frames = round(rate * seconds)
        deltas = [trace.sample(0.5 - 0.144 * i / frames).wheel for i in range(1, frames + 1)]
        deltas.append(trace.sample(0.356).wheel)
        assert all(delta >= 0 for delta in deltas)
        assert all(trace.sample(0.356).wheel == 0 for _ in range(rate))
        return sum(deltas)

    assert stroke(0.4) == stroke(1.2) == 7 * 120


def test_shake_and_release_recoil_do_not_generate_opposite_wheel() -> None:
    trace = Stroke(60)
    trace.engage()
    assert all(trace.sample(0.5 + (-1) ** i * 0.003).wheel == 0 for i in range(40))
    down = [trace.sample(0.5 + 0.004 * i).wheel for i in range(30)]
    assert sum(down) < 0 and max(down) == 0
    assert all(trace.sample(y).wheel <= 0 for y in [0.60, 0.58, 0.56])
    assert trace.sample(0.51, middle=0.9).wheel == 0
    assert all(trace.sample(0.5, middle=0.9).wheel == 0 for _ in range(20))


def test_deliberate_reversal_works_without_repinching() -> None:
    trace = Stroke()
    trace.engage()
    down = [trace.sample(0.50 + 0.004 * i).wheel for i in range(25)]
    up = [trace.sample(0.60 - 0.004 * i).wheel for i in range(35)]
    assert min(down) < 0 and max(up) > 0


@pytest.mark.parametrize(
    "cause", ["loss", "two-hands", "time-gap", "identity", "collapsed", "drag"]
)
def test_interrupted_stroke_discards_travel_and_requires_open(cause: str) -> None:
    trace = Stroke()
    trace.engage()
    identity = "new" if cause == "identity" else "one"
    if cause == "time-gap":
        trace.frame_id += trace.rate
    interrupted = trace.sample(
        0.8,
        hands={"loss": 0, "two-hands": 2}.get(cause, 1),
        hand_id=identity,
        palm=0.0 if cause == "collapsed" else 0.1,
        held=cause == "drag",
    )
    assert interrupted.wheel == 0
    assert all(trace.sample(0.80 - i * 0.01, hand_id=identity).wheel == 0 for i in range(15))
    assert not trace.sample(0.6, middle=0.9, hand_id=identity).captured
    states = [trace.sample(0.6 - i * 0.01, hand_id=identity) for i in range(15)]
    assert sum(a.wheel for a in states) > 0


def test_index_contact_and_ambiguous_fingertips_never_start_scroll() -> None:
    trace = Stroke()
    trace.sample(0.5, middle=0.9)
    for i in range(10):
        assert not trace.sample(0.5 + i * 0.01, middle=0.22, index=0.04).captured
    for i in range(10):
        state = trace.sample(0.5 + i * 0.01, middle=0.1, index=0.12)
        assert state.captured and not state.engaged and not state.wheel


@pytest.mark.parametrize("rate", [15, 30, 60])
def test_contact_between_enter_and_exit_preserves_acquisition_and_travel(rate: int) -> None:
    trace = Stroke(rate)
    assert not trace.sample(0.5, middle=0.90).captured
    assert trace.sample(0.5, middle=0.34).captured
    for _ in range(rate // 5):
        action = trace.sample(0.5, middle=0.43)
    assert action.engaged

    travel = [
        trace.sample(0.5 - 0.144 * frame / rate, middle=0.43).wheel for frame in range(1, rate + 1)
    ]
    travel.append(trace.sample(0.356, middle=0.43).wheel)
    assert all(delta >= 0 for delta in travel)
    assert sum(travel) == 7 * 120


@pytest.mark.parametrize("rate", [15, 30, 60])
@pytest.mark.parametrize("spike", ["range", "depth", "wrist"])
def test_single_spike_brakes_and_recovers_without_repinching(rate: int, spike: str) -> None:
    trace = Stroke(rate)
    trace.engage()
    for y in (0.48, 0.46, 0.44, 0.42):
        trace.sample(y, middle=0.43)

    y = 0.85 if spike == "wrist" else 0.38
    middle = 0.58 if spike == "range" else 0.43
    depth = 0.95 if spike == "depth" else 0
    paused = trace.sample(y, middle=middle, middle_depth=depth)
    assert paused.captured and paused.wheel == 0 and not paused.engaged

    # Do not carry motion from the bad sample into the recovered stroke.
    recovered = trace.sample(0.36, middle=0.43)
    assert recovered.captured and recovered.engaged and recovered.wheel == 0
    resumed = [trace.sample(y, middle=0.43).wheel for y in (0.34, 0.32, 0.30, 0.28)]
    assert sum(resumed) > 0 and all(delta >= 0 for delta in resumed)


def test_repeated_partial_opening_brakes_and_does_not_extend_release_settle() -> None:
    trace = Stroke(60)
    trace.engage()
    for y in (0.52, 0.54, 0.56, 0.58):
        trace.sample(y)

    actions = [trace.sample(0.58 - i * 0.015, middle=0.56) for i in range(9)]
    assert all(action.wheel == 0 and not action.engaged for action in actions)
    assert all(action.captured for action in actions[:8])
    assert not actions[-1].captured


@pytest.mark.parametrize(("middle", "index"), [(0.85, 0.9), (0.38, 0.15)])
def test_clear_opening_or_index_contact_stops_without_a_recovery_window(
    middle: float, index: float
) -> None:
    trace = Stroke(30)
    trace.engage()
    released = trace.sample(0.47, middle=middle, index=index)
    assert released == ScrollAction(captured=True, status="Released")
    # A rapid wrist reversal and renewed contact cannot produce a detent.
    recoil = trace.sample(0.56)
    assert recoil.wheel == 0 and not recoil.engaged


def test_configured_thresholds_adjust_acquisition_and_retention() -> None:
    default = Stroke()
    tuned = Stroke(control=PinchScroll(enter=0.43, exit=0.60))

    for trace in (default, tuned):
        trace.sample(0.5, middle=0.9)
    assert not default.sample(0.5, middle=0.40).captured
    assert tuned.sample(0.5, middle=0.40).captured
    total_wheel = 0
    for frame in range(1, 15):
        y = 0.5 - frame * 0.01
        assert default.sample(y, middle=0.54).wheel == 0
        action = tuned.sample(y, middle=0.54)
        assert action.engaged
        total_wheel += action.wheel
    assert total_wheel > 0


@pytest.mark.parametrize(
    ("enter", "exit"),
    [(0.0, 0.52), (0.52, 0.52), (0.53, 0.52), (float("nan"), 0.52), (0.36, float("inf"))],
)
def test_invalid_custom_thresholds_raise(enter: float, exit: float) -> None:
    with pytest.raises(ValueError, match="thresholds"):
        PinchScroll(enter=enter, exit=exit)
