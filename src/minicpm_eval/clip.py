"""Test inputs: one second of sound, plus an optional image, per step."""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import INPUT_RATE, read_audio, split_seconds


@dataclass
class Clip:
    name: str
    sounds: list[np.ndarray]
    images: list[bytes | None]  # JPEG bytes

    def __len__(self) -> int:
        return len(self.sounds)

    def with_tail(self, seconds: int) -> "Clip":
        """Add silence at the end, holding the last image, so a reply can finish."""
        silence = [np.zeros(INPUT_RATE, dtype=np.float32)] * seconds
        last = self.images[-1] if self.images else None
        return Clip(self.name, self.sounds + silence, self.images + [last] * seconds)


def load_folder(folder: Path) -> Clip:
    """Load a folder of 1-second files whose names sort in order (x_0000.wav, x_0000.jpg)."""
    sounds, images = [], []
    for wav in sorted(folder.glob("*.wav")):
        pieces = split_seconds(read_audio(wav))
        if len(pieces) != 1:
            raise ValueError(f"{wav} is {len(pieces)} seconds long, expected 1")
        sounds += pieces
        image = wav.with_suffix(".jpg")
        images.append(image.read_bytes() if image.exists() else None)
    if not sounds:
        raise ValueError(f"no .wav files in {folder}")
    return Clip(folder.name, sounds, images)


def load_recording(path: Path, image: Path | None = None) -> Clip:
    """Load an audio or video file. `image` shows one still picture throughout."""
    sounds = split_seconds(read_audio(path))
    if image is not None:
        images = [to_jpeg(image)] * len(sounds)
    else:
        images = _video_frames(path, len(sounds))
    return Clip(path.stem, sounds, images)


def to_jpeg(path: Path) -> bytes:
    """Read any image file as JPEG bytes."""
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "mjpeg", "-q:v", "3", "-"]
    return subprocess.run(command, check=True, capture_output=True).stdout


def _video_frames(path: Path, count: int) -> list[bytes | None]:
    """Take one frame per second, or None for every second if there is no video."""
    with tempfile.TemporaryDirectory() as tmp:
        command = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "fps=1", "-q:v", "3", f"{tmp}/%05d.jpg"]
        subprocess.run(command, capture_output=True)  # fails on audio-only files, which is fine
        frames = [f.read_bytes() for f in sorted(Path(tmp).glob("*.jpg"))]
    if not frames:
        return [None] * count
    return (frames + [frames[-1]] * count)[:count]
