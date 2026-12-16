import numpy as np
import pytest

from minicpm_eval.stopper import Stopper, means_carry_on
from minicpm_eval.timing import load_speech


@pytest.mark.parametrize("words", ["Uh-huh.", "阿哈", "Aha", "Mm-hmm", "Okay.", "Yeah, right.", "I see.", "Oh, okay.", "嗯。", "对，对。", "對", "恩", "你", "了解", "原來如此。", "", "..."])
def test_carry_on(words):
    assert means_carry_on(words)


@pytest.mark.parametrize(
    "words", ["Wait, stop.", "Okay, stop.", "Excuse me", "No.", "Right, but where is it?", "等一下", "好了，停。", "停！", "等", "Stop"]
)
def test_stop(words):
    assert not means_carry_on(words)


def run(kind, name, words, avatar_talking=True):
    sound = np.concatenate([np.zeros(16_000, np.float32), load_speech(kind, "en", name), np.zeros(16_000, np.float32)])
    stopper = Stopper(lambda samples: words)
    for i in range(0, len(sound), 800):
        stopper.hear(sound[i : i + 800], avatar_talking)
    return stopper


def test_an_interruption_pauses_quickly_then_stops():
    events = run("interruption", "restroom", "Wait, stop.").events
    assert [e["action"] for e in events] == ["pause", "stop"]
    assert 1.1 < events[0]["time"] < 1.4
    assert events[1]["time"] < 2.5


def test_an_acknowledgement_only_pauses():
    assert [e["action"] for e in run("acknowledgement", "okay", "Okay.").events] == ["pause", "resume"]


def test_does_nothing_while_the_avatar_is_quiet():
    assert run("interruption", "restroom", "Wait, stop.", avatar_talking=False).events == []


def test_the_model_is_told_to_listen_even_if_the_person_already_finished():
    stopper = run("interruption", "stop", "Stop, please.")
    assert not stopper.person_talking
    assert stopper.model_should_listen()
    assert not stopper.model_should_listen()


def test_the_model_is_not_told_to_listen_after_an_acknowledgement():
    assert not run("acknowledgement", "okay", "Okay.").model_should_listen()
