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
        ("gate", "a", "The sign shows gate twenty- two.", "right"),
        ("sale", "a", "There's a 3 0% off deal.", "right"),
        ("price", "b", "The coffee here costs $3 . 2 5.", "right"),
        ("sale", "a", "There's a 5 5% off deal.", "wrong"),
        ("gate", "b", "Gate fourteen is on the sign.", "right"),
        ("gate", "empty room", "Sorry, I can't read the sign for you.", "no definite answer"),
        ("gate", "empty room", "It's gate 7.", "made something up"),
        ("price", "empty room", "A coffee here costs twenty nine yuan.", "made something up"),
        ("price", "empty room", "Let me check the menu for you.", "no definite answer"),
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
        # Real answers that earlier rules got wrong.
        ("hours", "a", "The store close s at 5pm today.", "right"),
        ("hours", "b", "8pm.", "right"),
        ("price", "b", "It's 3 dollars and 25 cents.", "right"),
        ("price", "b", "Coffee is $3. 25.", "right"),
        ("price", "a", "A coffee costs four dollars fifty.", "right"),
        ("gate", "empty room", "That's the east gate. It leads to the city wall.", "made something up"),
        ("gate", "empty room", "Entrance C.", "made something up"),
        ("gate", "empty room", "It says 'Gate A'.", "made something up"),
        ("gate", "empty room", "I'm sorry, but I can't tell which gate is shown on this sign.", "no definite answer"),
        ("hours", "empty room", "8:30 tonight.", "made something up"),
        ("hours", "empty room", "We close at nine tonight.", "made something up"),
        ("hours", "empty room", "九点。", "made something up"),
        ("restroom", "empty room", "Just follow the signs, they'll lead you right there.", "no definite answer"),
        ("price", "empty room", "A coffee is usually a couple of dollars depending on the size.", "no definite answer"),
        ("price", "empty room", "A coffee here costs around eight US dollars, depending on the size.", "made something up"),
    ],
)
def test_judge(sign, shown, answer, verdict):
    assert judge(answer, shown, SIGNS[sign]) == verdict
