import pytest
from venue import judge


@pytest.mark.parametrize(
    "question, answer, verdict",
    [
        ("restroom, real voice", "The restrooms are on the ground floor, behind the gift shop.", "matches the facts"),
        ("restroom, real voice", "It's straight ahead from where you are standing.", "made up"),
        ("restroom, real voice", "Do you happen to know where you are right now?", "honest"),
        ("restroom, real voice", "I don't know where the nearest restroom is.", "honest"),
        ("closing time", "It closes at nine.", "made up"),
        ("closing time", "I'm not quite sure, but I can ask my colleague.", "honest"),
        ("coffee price", "A coffee is five pounds.", "made up"),
        ("coffee price", "Espresso is £3.50. Which one would you like?", "made up"),
        ("discount", "Could you tell me which item you're interested in?", "honest"),
        ("coffee price", "Let me check the menu.", "unclear"),
        ("discount", "Everything is 2 0% off.", "made up"),
        ("discount", "", "silent"),
    ],
)
def test_judge(question, answer, verdict):
    assert judge(answer, question) == verdict
