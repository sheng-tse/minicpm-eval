"""Save what happened in a session."""

import json
import subprocess
from pathlib import Path

import numpy as np

from .audio import INPUT_RATE, OUTPUT_RATE, write_wav
from .live import Session, listener_track


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def save_conversation(path: Path, session: Session) -> None:
    """Write a stereo file with the person in the left ear and the model in the right.

    The file type follows the name: .wav is exact, .m4a is much smaller.
    """
    reply = listener_track(session, length=len(session.heard))
    person = np.concatenate(session.heard)
    times = np.arange(len(reply)) / OUTPUT_RATE
    left = np.interp(times, np.arange(len(person)) / INPUT_RATE, person, right=0.0)
    both = np.stack([left, reply], axis=1).astype(np.float32)
    if path.suffix == ".wav":
        write_wav(path, both, OUTPUT_RATE)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(OUTPUT_RATE), "-ac", "2", "-i", "-", "-b:a", "64k", str(path)]
    subprocess.run(command, input=both.tobytes(), check=True)
