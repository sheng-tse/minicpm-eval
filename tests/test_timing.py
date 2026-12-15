import numpy as np

from minicpm_eval.audio import INPUT_RATE
from minicpm_eval.timing import Microphone, first_sound_after, is_sounding, silent_from


def test_microphone_places_speech_across_seconds():
    microphone = Microphone()
    end = microphone.say(np.ones(INPUT_RATE, dtype=np.float32), at=1.25)
    assert end == 2.25
    assert microphone.second(0).sum() == 0
    assert microphone.second(1).sum() == 0.75 * INPUT_RATE
    assert microphone.second(2).sum() == 0.25 * INPUT_RATE


def test_first_sound_ignores_speech_already_playing():
    spans = [(1.0, 3.0), (4.0, 5.0)]
    assert first_sound_after(spans, 2.0) == 4.0
    assert first_sound_after(spans, 5.0) is None


def test_is_sounding_bridges_short_pauses():
    spans = [(1.0, 2.0), (2.6, 4.0)]
    assert is_sounding(spans, 2.3)
    assert not is_sounding(spans, 5.0)


def test_silent_from():
    # A short pause is not a stop, but a long one is.
    assert silent_from([(0, 5.0), (5.5, 7.0), (10.0, 12.0)], t=4.0, until=15) == 7.0
    # Still talking when we stopped watching.
    assert silent_from([(0, 14.5)], t=4.0, until=15) is None
    # Already quiet.
    assert silent_from([(0, 3.0)], t=4.0, until=15) == 4.0
