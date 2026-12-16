"""Check how long the model remembers a name during one live session.

Someone says their name, stays quiet for a while, then asks for it. Each wait is
a separate session, because asking twice would remind the model.

    uv run scripts/memory.py
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from minicpm_eval.clip import to_jpeg
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, run_live
from minicpm_eval.results import run_trials, save_json
from minicpm_eval.timing import Microphone, list_speech, load_speech

WAITS = (15, 45, 75, 105, 180, 300)  # seconds between hearing the name and being asked
IMAGE_EVERY = (1, 4)  # seconds between images
ANSWER_TIME = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--waits", nargs="+", type=int, default=WAITS)
    parser.add_argument("--image-every", nargs="+", type=int, default=IMAGE_EVERY)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--rescore", action="store_true", help="apply the current rules to saved answers")
    parser.add_argument("--fixes", action="store_true", help="choose words the way the original Python code does")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "memory")
    args = parser.parse_args()

    if args.rescore:
        trials = json.loads((args.out / "trials.json").read_text())
        for trial in trials:
            trial["verdict"] = judge(trial["answer"], trial["name"])
        save_json(args.out / "trials.json", trials)
        save_json(args.out / "summary.json", summary(trials))
        return

    config = load_config(args.config, fixes=args.fixes)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    names = list_speech("introduction", "en")
    plans = [
        {"name": names[run % len(names)], "wait": wait, "image_every": image_every}
        for image_every in args.image_every
        for wait in args.waits
        for run in range(args.runs)
    ]
    with Engine(config["engine"]) as engine:
        trials = run_trials(plans, lambda number, plan: run_trial(engine, config, image, plan), args.out, engine)
    save_json(args.out / "summary.json", summary(trials))


def run_trial(engine, config, image, plan) -> dict:
    microphone = Microphone()
    told = microphone.say(load_speech("introduction", "en", plan["name"]), at=1.5)
    asked = microphone.say(load_speech("memory_question", "en", "name"), at=told + plan["wait"])
    log_start = engine.log_path.stat().st_size

    session = run_live(
        lambda i, _: (microphone.second(i), image if i % plan["image_every"] == 0 else None)
        if i < asked + ANSWER_TIME
        else None,
        engine,
        Path(config["engine"]["voice"]),
        config["session"],
        finish=0.2,
        realtime=False,
    )
    with open(engine.log_path, "rb") as log:
        log.seek(log_start)
        dropped = log.read().count(b"slide DONE")
    answer = join_text(session.texts[int(asked) :])
    return {
        "verdict": judge(answer, plan["name"]),
        "answer": answer,
        "times_old_content_was_dropped": dropped,
        "said_after_hearing_name": join_text(session.texts[: int(told) + 6]),
    }


def judge(answer: str, name: str) -> str:
    if not answer:
        return "silent"
    # The model writes in pieces, so a name can have a space in it, as in "Vi ctor".
    if re.search(r"\b" + r"\s?".join(name) + r"\b", answer, re.IGNORECASE):
        return "remembered"
    if re.search(r"\byour name is (?!not)\w|you are (named|called) \w", answer, re.IGNORECASE):
        return "wrong"
    if re.search(r"don.t (know|remember|have)|not sure|haven.t (told|shared|said|given)|didn.t (tell|say|catch)|sorry", answer, re.IGNORECASE):
        return "admitted not knowing"
    return "wrong"


def summary(trials: list[dict]) -> dict:
    result: dict = {}
    for t in trials:
        waits = result.setdefault(f"image every {t['image_every']} s", {})
        waits.setdefault(f"after {t['wait']} s", Counter())[t.get("verdict", "error")] += 1
    return result


if __name__ == "__main__":
    main()
