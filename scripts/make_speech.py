"""Turn the lines in data/prompts.toml and data/photos.toml into audio files, using the voices built into macOS.

    uv run scripts/make_speech.py
"""

import subprocess
import tempfile
import tomllib
from pathlib import Path

import numpy as np

from minicpm_eval.audio import INPUT_RATE, loud_spans, read_audio, write_wav
from minicpm_eval.config import ROOT

LOUDNESS_DB = -22


def main() -> None:
    prompts = tomllib.loads((ROOT / "data" / "prompts.toml").read_text())
    voices = prompts.pop("voices")
    photos = tomllib.loads((ROOT / "data" / "photos.toml").read_text())["photo"]
    prompts["photo_question"] = {
        "en": {f"{photo}_{name}": q["question"] for photo, questions in photos.items() for name, q in questions.items()}
    }
    for kind, languages in prompts.items():
        for language, lines in languages.items():
            for number, (name, text) in enumerate(lines.items()):
                path = ROOT / "data" / "speech" / kind / language / f"{name}.wav"
                if path.exists():
                    continue  # delete a file to make it again
                speech = speak(text, voices["crowd"][number] if kind == "crowd" else voices[language])
                write_wav(path, speech, INPUT_RATE)
                print(f"{path.relative_to(ROOT)}  {len(speech) / INPUT_RATE:.2f} s")


def speak(text: str, voice: str) -> np.ndarray:
    """Say `text`, trim the silence around it and set the loudness."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "speech.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(path), text], check=True)
        samples = read_audio(path)
    spans = loud_spans(samples, INPUT_RATE)
    if not spans:
        raise RuntimeError(f"voice {voice} made no sound for: {text}")
    samples = samples[int(spans[0][0] * INPUT_RATE) : int(spans[-1][1] * INPUT_RATE)]
    gain = 10 ** (LOUDNESS_DB / 20) / np.sqrt((samples**2).mean())
    return np.clip(samples * gain, -1, 1)


if __name__ == "__main__":
    main()
