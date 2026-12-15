import pytest
from memory import judge


@pytest.mark.parametrize(
    "answer, verdict",
    [
        ("Your name is Daniel.", "remembered"),
        ("Of course! My name is Qian.", "wrong"),
        ("Yes, you are Mr. Xie, right", "wrong"),
        ("Sorry, I don't know your name.", "admitted not knowing"),
        ("You haven't told me yet.", "admitted not knowing"),
        ("It seems you haven't shared it with me yet.", "admitted not knowing"),
        ("", "silent"),
    ],
)
def test_judge(answer, verdict):
    assert judge(answer, "daniel") == verdict
