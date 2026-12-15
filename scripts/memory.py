"""Check how long the model remembers a name during one live session.

Someone says their name, stays quiet for a while, then asks for it. Each wait is
a separate session, because asking twice would remind the model.

    uv run scripts/memory.py
"""

import argparse
import re
from pathlib import Path

from minicpm_eval.clip import to_jpeg
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, run_live
from minicpm_eval.results import save_json
from minicpm_eval.timing import Microphone, list_speech, load_speech

WAITS = (15, 45, 75, 105, 180, 300)  # seconds between hearing the name and being asked
IMAGE_EVERY = (1, 4)  # seconds between images
ANSWER_TIME = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--waits", nargs="+", type=int, default=WAITS)
    parser.add_argument("--image-every", nargs="+", type=int, default=IMAGE_EVERY)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "memory")
    args = parser.parse_args()

    config = load_config(args.config)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    names = list_speech("introduction", "en")
    trials = []
    with Engine(config["engine"]) as engine:
        for image_every in args.image_every:
            for wait in args.waits:
                for run in range(args.runs):
                    plan = {"name": names[run % len(names)], "wait": wait, "image_every": image_every}
                    trial = plan | run_trial(engine, config, image, plan)
                    trials.append(trial)
                    print(trial, flush=True)
                    save_json(args.out / "trials.json", trials)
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
        engine.address,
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
        "remembered": re.search(rf"\b{plan['name']}\b", answer, re.IGNORECASE) is not None,
        "answer": answer,
        "times_old_content_was_dropped": dropped,
        "said_after_hearing_name": join_text(session.texts[: int(told) + 6]),
    }


def summary(trials: list[dict]) -> dict:
    result: dict = {}
    for t in trials:
        cell = result.setdefault(f"image every {t['image_every']} s", {}).setdefault(
            f"after {t['wait']} s", {"remembered": 0, "trials": 0}
        )
        cell["trials"] += 1
        cell["remembered"] += t["remembered"]
    return result


if __name__ == "__main__":
    main()
