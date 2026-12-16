"""Check the stop detector on its own: does it tell "uh-huh" from a real interruption?

Plays every line many times at different loudness, with different amounts of
noise, and at different moments, after the same person has asked something. Then
it does the same with people nearby who talk more quietly, which it should ignore.
It doesn't need the model, so it is quick.

    uv run scripts/stopper_accuracy.py
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from minicpm_eval.audio import INPUT_RATE
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.results import save_json
from minicpm_eval.stopper import quick_stopper
from minicpm_eval.timing import SPEECH, list_speech, load_speech

NOISE_DB = (None, -50, -40)  # background noise; the voice is at about -22
GAIN_DB = (-8, 0, 6)
NEARBY_DB = (-10, -15)  # how much quieter than the visitor the people nearby are


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speech", nargs="+", type=Path, default=[SPEECH])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "stopper_accuracy")
    args = parser.parse_args()

    config = load_config(DEFAULT_CONFIG)
    random = np.random.default_rng(0)
    results, heard = defaultdict(Counter), defaultdict(Counter)
    pauses = []
    for folder in args.speech:
        for kind in ("interruption", "acknowledgement"):
            for language in ("en", "zh"):
                for name in list_speech(kind, language, folder):
                    line = load_speech(kind, language, name, folder)
                    question = load_speech("question", language, "gift", folder)
                    key = f"{folder.name}/{language}/{kind}/{name}"
                    for _ in range(args.repeat):
                        for noise in NOISE_DB:
                            for gain in GAIN_DB:
                                stopper, start = play(config, language, question, line, noise, gain, gain, random)
                                last = stopper.events[-1] if stopper.events else {"action": "ignored"}
                                results[key][last["action"]] += 1
                                if last.get("words"):
                                    heard[key][last["words"]] += 1
                                if kind == "interruption" and stopper.events:
                                    pauses.append(stopper.events[0]["time"] - start)
                    wanted = {"stop"} if kind == "interruption" else {"resume", "ignored"}
                    right = sum(n for action, n in results[key].items() if action in wanted)
                    total = sum(results[key].values())
                    wrong = "" if right == total else f"  heard: {dict(heard[key].most_common(5))}"
                    print(f"{key:45} {right}/{total}{wrong}", flush=True)

    summary = {}
    for kind, wanted in (("interruption", {"stop"}), ("acknowledgement", {"resume", "ignored"})):
        own = [c for key, c in results.items() if f"/{kind}/" in key]
        summary[kind] = {"right": sum(c[a] for c in own for a in wanted), "total": sum(sum(c.values()) for c in own)}
    ignored = Counter()
    for name in list_speech("crowd", "en"):
        for nearby in NEARBY_DB:
            for noise in NOISE_DB:
                for _ in range(args.repeat):
                    line, question = load_speech("crowd", "en", name), load_speech("question", "en", "gift")
                    stopper, _ = play(config, "en", question, line, noise, 0, nearby, random)
                    ignored["paused or stopped" if stopper.events else "ignored"] += 1
    print(f"people nearby: {dict(ignored)}")
    summary["people_nearby"] = {"right": ignored["ignored"], "total": sum(ignored.values())}
    summary["seconds_until_paused"] = {
        "median": round(float(np.median(pauses)), 2),
        "p95": round(float(np.percentile(pauses, 95)), 2),
    }
    print(summary)
    save_json(args.out / "summary.json", summary | {"lines": {k: dict(v) for k, v in results.items()}})


def play(config, language, question, line, noise_db, question_db, line_db, random):
    """Ask `question`, then say `line` while the avatar answers."""
    answer = len(question) / INPUT_RATE + 1  # when the avatar starts talking
    start = answer + 1 + random.uniform(0, 0.5)
    sound = np.zeros(int((start + 2.5) * INPUT_RATE) + len(line), dtype=np.float32)
    sound[: len(question)] = question * 10 ** (question_db / 20)
    begin = int(start * INPUT_RATE)
    sound[begin : begin + len(line)] = line * 10 ** (line_db / 20)
    if noise_db is not None:
        sound += random.normal(0, 10 ** (noise_db / 20), len(sound)).astype(np.float32)
    stopper = quick_stopper(config, language)
    step = INPUT_RATE // 20
    for i in range(0, len(sound), step):
        stopper.hear(sound[i : i + step], avatar_talking=i >= answer * INPUT_RATE)
    return stopper, start


if __name__ == "__main__":
    main()
