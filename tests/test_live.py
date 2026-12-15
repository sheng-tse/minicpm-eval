import numpy as np

from minicpm_eval.audio import OUTPUT_RATE
from minicpm_eval.live import Session, Sound, listener_track


def test_pieces_never_overlap_and_late_ones_leave_a_gap():
    one_second = np.ones(OUTPUT_RATE, dtype=np.float32)
    session = Session(sounds=[Sound(1.0, one_second), Sound(1.5, one_second), Sound(4.0, one_second)])
    track = listener_track(session, length=6)
    loud = [bool(track[int(t * OUTPUT_RATE)]) for t in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5)]
    assert loud == [False, True, True, False, True, False]
