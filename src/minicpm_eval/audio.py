"""Read, write and slice audio. Samples are mono float32 between -1 and 1."""

import subprocess
import wave
from pathlib import Path

import numpy as np

INPUT_RATE = 16_000  # what the model listens to
OUTPUT_RATE = 24_000  # what the model speaks


def read_audio(path: Path, rate: int = INPUT_RATE, channel: int | None = None) -> np.ndarray:
    """Read the sound from any audio or video file, resampled to `rate`.

    `channel` picks one side of a stereo file. Otherwise all channels are mixed.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"no such file: {path}")
    mix = ["-ac", "1"] if channel is None else ["-af", f"pan=mono|c0=c{channel}"]
    command = ["ffmpeg", "-v", "error", "-i", str(path), *mix, "-ar", str(rate), "-f", "f32le", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    """Write 16-bit WAV. `samples` has shape (n,) or (n, channels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


def split_seconds(samples: np.ndarray, rate: int = INPUT_RATE) -> list[np.ndarray]:
    """Cut into 1-second pieces, padding the last one with silence."""
    count = int(np.ceil(len(samples) / rate))
    padded = np.zeros(count * rate, dtype=np.float32)
    padded[: len(samples)] = samples
    return list(padded.reshape(count, rate))


def skip_opening_noise(samples: np.ndarray, rate: int = OUTPUT_RATE) -> np.ndarray:
    """Remove the noise that starts most of the model's replies.

    It is a burst in the first 0.2 s, often followed by a small blip, and then a
    gap before the first word.
    """
    spans = loud_spans(samples, rate, threshold_db=-50, max_gap=0.06)
    noise = 0
    while noise < len(spans) - 1 and _is_opening_noise(*spans[noise]):
        noise += 1
    if noise == 0:
        return samples
    word = spans[noise][0]
    return samples[max(0, int((word - 0.02) * rate)) :]


def _is_opening_noise(start: float, end: float) -> bool:
    burst = start < 0.05 and end <= 0.2
    blip = start < 0.35 and end - start <= 0.08
    return burst or blip


def loud_spans(samples: np.ndarray, rate: int, threshold_db: float = -45, max_gap: float = 0.2) -> list[tuple[float, float]]:
    """Find (start, end) times in seconds where there is sound.

    Quiet gaps shorter than `max_gap` seconds count as part of the same span.
    """
    step = rate // 50
    count = len(samples) // step
    if count == 0:
        return []
    frames = samples[: count * step].reshape(count, step)
    loud = np.sqrt((frames**2).mean(axis=1)) > 10 ** (threshold_db / 20)

    spans: list[list[float]] = []
    for i in np.flatnonzero(loud):
        start, end = i * step / rate, (i + 1) * step / rate
        if spans and start - spans[-1][1] <= max_gap:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    return [(float(a), float(b)) for a, b in spans]
