import numpy as np

from minicpm_eval.audio import OUTPUT_RATE
from minicpm_eval.player import Player

ONE_SECOND = np.ones(OUTPUT_RATE, dtype=np.float32)


def heard(player, *times):
    return [bool(player.track[int(t * OUTPUT_RATE)]) for t in times]


def test_pause_and_resume_lose_nothing():
    player = Player()
    player.add(ONE_SECOND)
    player.advance(0.5)
    player.paused = True
    player.advance(1.5)
    player.paused = False
    player.advance(3)
    assert heard(player, 0.25, 1.0, 1.75, 2.25) == [True, False, True, False]
    assert player.track.sum() == OUTPUT_RATE


def test_drop_goes_quiet_at_once():
    player = Player()
    player.add(ONE_SECOND)
    player.add(ONE_SECOND)
    player.advance(0.5)
    player.drop()
    player.advance(3)
    assert heard(player, 0.4, 0.6, 1.5) == [True, False, False]
    assert not player.is_talking()


def test_a_short_pause_still_counts_as_talking():
    player = Player()
    player.add(ONE_SECOND)
    player.advance(1.4)
    assert player.is_talking()
    player.advance(2)
    assert not player.is_talking()
