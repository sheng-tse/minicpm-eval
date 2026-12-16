import pytest
from interruptions import starts_like, went_back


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


def test_notices_words_left_over_from_the_old_reply():
    assert starts_like("Of course, what would you like to know?", "Of course, what would you like to know?")
    assert starts_like("Kuo, of course, what?", "Of course, what would you like to know?")
    assert not starts_like("He had a white cat. Oh, I see.", "Oh I see, please go ahead and ask your question.")
