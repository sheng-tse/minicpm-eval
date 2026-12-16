import pytest
from interruptions import went_back


@pytest.mark.parametrize(
    "texts, start, expected",
    [
        # "Stop, please" at 12.2, and the story simply goes on.
        (["", "", *["story"] * 21], 12.2, True),
        # It listens, then answers.
        ([*["story"] * 16, "", "", "There is no restroom in", "this place."], 15.7, False),
        # It finishes the second it had started, then listens.
        ([*["story"] * 15, "", "", ""], 12.7, False),
    ],
)
def test_went_back(texts, start, expected):
    assert went_back(texts, start) is expected
