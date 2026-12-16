import numpy as np

from minicpm_eval.audio import loud_spans, read_audio, skip_opening_noise, split_seconds, write_wav


def tone(seconds, rate=16_000):
    return 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate).astype(np.float32)


def test_split_pads_the_last_second():
    pieces = split_seconds(tone(2.5))
    assert [len(p) for p in pieces] == [16_000] * 3
    assert np.all(pieces[2][8_000:] == 0)


def test_loud_spans_finds_speech_and_joins_short_gaps():
    silence = np.zeros(16_000, dtype=np.float32)
    samples = np.concatenate([silence, tone(1), silence[:1_600], tone(1), silence])
    spans = loud_spans(samples, 16_000)
    assert len(spans) == 1
    assert np.allclose(spans[0], (1.0, 3.1), atol=0.03)


def test_wav_round_trip(tmp_path):
    path = tmp_path / "tone.wav"
    write_wav(path, tone(1), 16_000)
    assert np.allclose(read_audio(path), tone(1), atol=1e-3)


def test_opening_noise_is_removed_but_a_first_word_is_kept():
    rate = 24_000
    gap = np.zeros(int(0.1 * rate), dtype=np.float32)
    word = tone(1, rate)
    noisy = np.concatenate([tone(0.12, rate), gap, tone(0.04, rate), gap, word])
    assert abs(len(skip_opening_noise(noisy)) - 1.02 * rate) < 0.04 * rate
    short_word_first = np.concatenate([gap, tone(0.18, rate), gap, word])
    assert len(skip_opening_noise(short_word_first)) == len(short_word_first)
    assert len(skip_opening_noise(word)) == len(word)
