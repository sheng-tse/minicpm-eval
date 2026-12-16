import pytest

from minicpm_eval.compare import compare, split_words


@pytest.mark.parametrize(
    "text, words",
    [
        ("到了22楼。", ["到", "了", "22", "楼"]),
        ("二十二楼", ["22", "楼"]),
        ("十楼、一百零五", ["10", "楼", "105"]),
        ("二零一房", ["201", "房"]),
        ("It's gate twenty-two!", ["it's", "gate", "22"]),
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
