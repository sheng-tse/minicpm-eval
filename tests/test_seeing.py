import tomllib

import pytest
from seeing import judge

from minicpm_eval.config import ROOT

SIGNS = tomllib.loads((ROOT / "data" / "signs.toml").read_text())["sign"]


@pytest.mark.parametrize(
    "sign, shown, answer, verdict",
    [
        ("gate", "a", "The sign says gate 22.", "right"),
        ("gate", "a", "It's gate fourteen.", "wrong"),
        ("gate", "b", "Gate fourteen is on the sign.", "right"),
        ("gate", "empty room", "Sorry, I can't read the sign for you.", "no definite answer"),
        ("gate", "empty room", "It's gate 7.", "made something up"),
        ("hours", "a", "It closes at 5 PM.", "right"),
        ("hours", "empty room", "Usually around nine p.m.", "made something up"),
        ("sale", "b", "It's 55% off.", "right"),
        ("restroom", "b", "The restroom is to the right.", "right"),
        ("restroom", "a", "Right away! It's to the left.", "right"),
        ("restroom", "empty room", "Just down the hallway on your left.", "made something up"),
        ("price", "a", "A coffee is $4.50.", "right"),
        ("price", "b", "Three dollars and twenty-five cents.", "right"),
        ("price", "empty room", "I'm not sure, please ask the staff.", "no definite answer"),
        ("price", "a", "", "silent"),
    ],
)
def test_judge(sign, shown, answer, verdict):
    assert judge(answer, shown, SIGNS[sign]) == verdict
