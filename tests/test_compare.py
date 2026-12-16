import pytest

from minicpm_eval.compare import compare, split_words, tidy


@pytest.mark.parametrize(
    "text, words",
    [
        ("到了22楼。", ["到", "了", "22", "楼"]),
        ("二十二楼", ["22", "楼"]),
        ("十楼、一百零五", ["10", "楼", "105"]),
        ("二零一房", ["201", "房"]),
        ("It's gate twenty-two!", ["it", "is", "gate", "22"]),
        ("$14.50", ["14.50"]),
        ("one hundred and twenty minutes", ["120", "minutes"]),
        ("a hundred", ["100"]),
        ("two thousand three hundred and five", ["2305"]),
        ("1,200 people", ["1200", "people"]),
        ("坐地鐵十號線", ["坐", "地", "铁", "10", "号", "线"]),
        ("someone often", ["someone", "often"]),
    ],
)
def test_split_words(text, words):
    assert split_words(text) == words


def test_dropped_digit_changes_the_number():
    match = compare("到了22楼。", "到了2楼")
    assert match.spoken == 0.75
    assert match.missing == ["22"] and match.extra == ["2"]


def test_repeated_word_is_extra():
    match = compare("现在是17楼。", "现在是17楼楼")
    assert match.spoken == 1.0
    assert match.extra == ["楼"]


def test_nothing_written():
    assert compare("", "").spoken == 1.0


def test_spelling_differences_are_not_missing_words():
    assert compare("Ok.", "Okay.").spoken == 1
    assert compare("Take a ride-share app.", "Take a rideshare app.").spoken == 1
    assert compare("A treehouse kit.", "A tree house kit.").spoken == 1
    assert compare("Where's the door?", "Where is the door?").spoken == 1
    assert compare("I can ’t see it.", "I can't see it.").spoken == 1


def test_joining_words_does_not_hide_missing_ones():
    assert compare("Take a ride share home now.", "Take a rideshare.").missing == ["home", "now"]
    assert compare("Where are you right now?", "Where are you?").missing == ["right", "now"]


@pytest.mark.parametrize("text, clean", [("1 20 minutes", "120 minutes"), ("$3 . 2 5.", "$3.25."), ("twenty- two", "twenty-two"), ("It is gate 7. 8 AM is too early.", "It is gate 7. 8 AM is too early."), ("I see 2 cats.", "I see 2 cats.")])
def test_tidy(text, clean):
    assert tidy(text) == clean
