"""Place speech at exact times and measure when the model starts and stops."""

from pathlib import Path

import numpy as np

from .audio import INPUT_RATE, OUTPUT_RATE, loud_spans, read_audio
from .config import ROOT
from .live import Session, listener_track


SPEECH = ROOT / "data" / "speech"  # made by scripts/make_speech.py


def load_speech(kind: str, language: str, name: str, folder: Path = SPEECH) -> np.ndarray:
    """Load one spoken line. `folder` can hold recordings of a real person instead."""
    return read_audio(folder / kind / language / f"{name}.wav")


def list_speech(kind: str, language: str, folder: Path = SPEECH) -> list[str]:
    return sorted(p.stem for p in (folder / kind / language).glob("*.wav"))


class Microphone:
    """What the model hears: silence, plus any speech placed at a chosen time."""

    def __init__(self) -> None:
        self.parts: list[tuple[int, np.ndarray]] = []

    def say(self, speech: np.ndarray, at: float) -> float:
        """Start `speech` at time `at` and return the time it ends."""
        begin = round(at * INPUT_RATE)
        self.parts.append((begin, speech))
        return (begin + len(speech)) / INPUT_RATE

    def second(self, i: int) -> np.ndarray:
        """The sound between times i and i + 1."""
        return self.between(i, i + 1)

    def between(self, start: float, end: float) -> np.ndarray:
        left, right = round(start * INPUT_RATE), round(end * INPUT_RATE)
        out = np.zeros(right - left, dtype=np.float32)
        for begin, speech in self.parts:
            a, b = max(begin, left), min(begin + len(speech), right)
            if a < b:
                out[a - left : b - left] += speech[a - begin : b - begin]
        return out


def reply_spans(session: Session) -> list[tuple[float, float]]:
    """When the model can be heard, as (start, end) times."""
    return loud_spans(listener_track(session), OUTPUT_RATE)


def first_sound_after(spans: list[tuple[float, float]], t: float) -> float | None:
    """When sound first starts after `t`. Sound already playing at `t` doesn't count."""
    return next((start for start, _ in spans if start >= t), None)


def first_word_after(track: np.ndarray, t: float) -> float | None:
    """When the first real word starts after `t`, ignoring the short noise before most replies."""
    spans = loud_spans(track, OUTPUT_RATE, threshold_db=-50, max_gap=0.06)
    return next((start for start, end in spans if start >= t and end - start > 0.2), None)


def is_sounding(spans: list[tuple[float, float]], t: float, slack: float = 0.5) -> bool:
    """Whether the model is talking at `t`, allowing for short pauses between words."""
    return any(start - slack <= t <= end + slack for start, end in spans)


def silent_from(spans: list[tuple[float, float]], t: float, until: float, gap: float = 1.2) -> float | None:
    """When the model goes quiet after `t`: the first silence of at least `gap` seconds.

    Pauses inside a sentence are shorter than `gap`. Returns None if it is
    still talking at `until`.
    """
    quiet = t
    for start, end in spans:
        if end <= t:
            continue
        if start - quiet >= gap:
            break
        quiet = max(quiet, end)
    return quiet if until - quiet >= gap else None


def summarize(values: list[float]) -> dict:
    """Median and spread of a list of times."""
    if not values:
        return {"count": 0}
    a = np.array(values)
    return {
        "count": len(values),
        "median": round(float(np.median(a)), 2),
        "p10": round(float(np.percentile(a, 10)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "min": round(float(a.min()), 2),
        "max": round(float(a.max()), 2),
    }
