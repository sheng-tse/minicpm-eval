"""Save what happened in a session."""

import json
import random
import subprocess
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .audio import INPUT_RATE, OUTPUT_RATE, write_wav
from .engine import Engine
from .live import EngineStuck, Session, listener_track


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def sample(plans: list[dict], count: int | None) -> list[dict]:
    """Pick `count` plans to try out a run before doing all of it.

    Even steps can keep landing on the same few lines when a list repeats, so pick
    at random, but always the same ones.
    """
    if not count or count >= len(plans):
        return plans
    return [plans[i] for i in sorted(random.Random(1).sample(range(len(plans)), count))]


class ResultsLookWrong(SystemExit):
    """Ends the program with code 3, so nothing carries on with bad results."""

    def __init__(self, reason: str) -> None:
        print(f"STOPPED: {reason}", flush=True)
        super().__init__(3)


def said_nothing(trial: dict) -> bool:
    return "text_by_second" in trial and not any(trial["text_by_second"])


def find_problem(trials: list[dict], usable: Callable[[dict], bool] = lambda t: True) -> str | None:
    """Look for signs that a run has gone wrong, so it can stop early instead of finishing with bad results."""
    if trials and said_nothing(trials[-1]):
        return "the model said nothing, even after trying again"
    recent = trials[-8:]
    if len(recent) == 8:
        if sum("error" in t for t in recent) >= 3:
            return "3 of the last 8 trials failed"
        if sum(t.get("undisturbed") is False for t in recent) >= 3:
            return "3 of the last 8 trials were disturbed by another program"
        if sum(not usable(t) for t in recent) >= 5:
            return "5 of the last 8 trials can't be used"
    return None


def run_trials(
    plans: list[dict],
    run: Callable[[int, dict], dict],
    folder: Path,
    engine: Engine,
    attempts: int = 3,
    usable: Callable[[dict], bool] = lambda t: True,
) -> list[dict]:
    """Run every plan, saving after each one, and return all results.

    An unfinished run continues where it stopped. The engine sometimes gets stuck
    when a session ends while the model is talking, so restart it and try again.
    Any other failure is also retried and then recorded, so one bad trial can't
    end a long run. A run whose results stop making sense does end, see find_problem.
    `usable` says whether a trial counts towards the result.
    """
    path = folder / "trials.json"
    unfinished = path.exists() and not (folder / "summary.json").exists()
    trials = json.loads(path.read_text()) if unfinished else []
    # An old summary would make a crash look like a finished run.
    (folder / "summary.json").unlink(missing_ok=True)
    if trials:
        print(f"continuing after {len(trials)} saved trials", flush=True)
    for number, plan in enumerate(plans):
        if number < len(trials):
            continue
        for attempt in range(1, attempts + 1):
            try:
                trial = plan | run(number, plan)
                if said_nothing(trial):
                    # Try again on the same engine. Restarting it could hide a fault that builds up.
                    print(f"trial {number}: the model said nothing, trying once more", flush=True)
                    trial = plan | run(number, plan) | {"first_try_was_silent": True}
                break
            except Exception as error:
                if not isinstance(error, EngineStuck):
                    traceback.print_exc()
                print(f"trial {number}: {error}; restarting the engine", flush=True)
                trial = plan | {"error": f"{type(error).__name__}: {error}"}
                engine.restart()
        trials.append(trial)
        print(trial, flush=True)
        save_json(path, trials)
        if problem := find_problem(trials, usable):
            raise ResultsLookWrong(f"after {len(trials)} of {len(plans)} trials, {problem}")
    return trials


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
