from dataclasses import dataclass

import pytest

from pinch_pilot.button_aim import ButtonAim, Point, Rect


@dataclass
class Buttons:
    size: tuple[int, int] = (1001, 801)
    targets: tuple[Rect, ...] = ((100, 200, 120, 220),)

    def query(self, x: int, y: int) -> tuple[Rect, ...]:
        return self.targets


def frame(aim: ButtonAim, p: Point, t: float, hand: str = "right") -> tuple[int, int] | None:
    result = aim.correction(p[0] / 1000, p[1] / 800, t, hand)
    return (round(result[0] * 1000), round(result[1] * 800)) if result is not None else None


def test_close_miss_is_corrected_once_and_can_be_left_slowly() -> None:
    aim = ButtonAim(Buttons())
    assert frame(aim, (95, 213), 0.0) is None
    assert frame(aim, (96, 214), 0.04) is None
    assert frame(aim, (95, 213), 0.08) == (104, 213)
    for i, x in enumerate([104, 102, 99, 97, 94, 90], 1):
        assert frame(aim, (x, 213), 0.08 + i * 0.09) is None
    assert frame(aim, (78, 213), 0.70) is None
    assert frame(aim, (95, 213), 0.78) is None
    assert frame(aim, (95, 213), 0.87) == (104, 213)


@pytest.mark.parametrize("x,expected", [(122, None), (121, None), (119, 115), (126, 130)])
def test_close_neighbors_prefer_inside_and_decline_ambiguous_gap(
    x: int, expected: int | None
) -> None:
    buttons = Buttons(targets=((100, 200, 120, 220), (126, 200, 146, 220)))
    aim = ButtonAim(buttons)
    frame(aim, (x, 211), 0.0)
    result = frame(aim, (x, 211), 0.09)
    assert result == ((expected, 211) if expected is not None else None)


def test_sweeps_tracking_breaks_and_missing_targets_receive_no_correction() -> None:
    buttons = Buttons()
    aim = ButtonAim(buttons)
    for i in range(11):
        assert frame(aim, (55 + i * 7, 213), i / 30) is None
    assert frame(aim, (125, 213), 0.46, "left") is None
    assert frame(aim, (125, 213), 1.0, "left") is None
    buttons.targets = ()
    assert frame(aim, (125, 213), 1.1, "left") is None
    buttons.targets = ((0, 0, 1000, 800),)
    assert frame(aim, (125, 213), 1.19, "left") is None
