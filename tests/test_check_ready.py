import pytest
from check_ready import problems

REPLY = {"question": "latte", "written": "Hi there.", "share_spoken": 1.0, "delay_to_first_word": 2.5, "text_by_second": ["", "Hi there.", "", "", ""]}
STOP = {"kind": "interruption", "line": "stop", "talking_when_cut_in": True, "quiet_after": 0.0, "went_back_to_old_reply": False, "stopper_events": [{"action": "stop"}], "text_by_second": ["", "Once"]}
CARRY_ON = STOP | {"kind": "acknowledgement", "line": "okay", "quiet_after": None, "stopper_events": [{"action": "resume"}]}


def test_one_disturbed_trial_is_left_out():
    assert problems([REPLY] * 5 + [REPLY | {"undisturbed": False, "share_spoken": 0.1}]) == []


def test_good_trials_pass():
    assert problems([REPLY] * 5) == []
    assert problems([STOP, CARRY_ON]) == []


@pytest.mark.parametrize(
    "trials, problem",
    [
        ([REPLY] * 5 + [{"error": "lost"}], "failed"),
        ([REPLY] * 5 + [REPLY | {"text_by_second": ["", ""]}], "said nothing"),
        ([REPLY] * 3 + [REPLY | {"undisturbed": False}] * 3, "kept slowing"),
        ([REPLY | {"share_spoken": 0.8}] * 5, "80% of the words"),
        ([REPLY | {"delay_to_first_word": 4.2}] * 5, "4.2 s to start"),
        ([STOP | {"quiet_after": 2.0}], "did not stop"),
        ([STOP | {"quiet_after": None}], "did not stop"),
        ([STOP | {"went_back_to_old_reply": True}], "did not stop"),
        ([CARRY_ON | {"stopper_events": [{"action": "stop"}]}], "stopped for"),
        ([STOP] + [STOP | {"talking_when_cut_in": False}] * 3, "can be used"),
    ],
)
def test_bad_trials_are_caught(trials, problem):
    assert any(problem in p for p in problems(trials))
