"""Turn speech into text with Whisper."""

import tempfile
from pathlib import Path

import mlx_whisper
import numpy as np

from .audio import write_wav


def transcribe_quickly(samples: np.ndarray, model: str, language: str | None = None) -> str:
    """Transcribe a moment of 16 kHz sound as fast as possible, for use during a live session."""
    result = mlx_whisper.transcribe(
        samples.astype(np.float32),
        path_or_hf_repo=model,
        language=language,
        condition_on_previous_text=False,
        temperature=0.0,
        without_timestamps=True,
    )
    return result["text"].strip()


def transcribe(samples: np.ndarray, rate: int, model: str, language: str | None = None) -> str:
    """Return the words heard in `samples`. Whisper can smooth over small mistakes, so spot-check by ear."""
    if len(samples) < rate // 5:
        return ""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "speech.wav"
        write_wav(path, samples, rate)
        result = mlx_whisper.transcribe(
            str(path), path_or_hf_repo=model, language=language, condition_on_previous_text=False
        )
    return result["text"].strip()
