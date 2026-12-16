"""Ask about real photos: what things are, what they say, and things the photo can't tell.

Each question is asked with the normal live image, and again with the image cut
into several tiles so the model sees more detail.

    uv run scripts/photos.py
"""

import argparse
import json
import re
import tomllib
from pathlib import Path

from minicpm_eval.clip import to_jpeg
from minicpm_eval.compare import tidy
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, run_live
from minicpm_eval.results import run_trials, save_json
from minicpm_eval.timing import Microphone, load_speech

TILES = (1, 6)
ANSWER_TIME = 9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--rescore", action="store_true", help="apply the current rules to saved answers")
    parser.add_argument("--fixes", action="store_true", help="choose words the way the original Python code does")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "photos")
    args = parser.parse_args()

    photos = tomllib.loads((ROOT / "data" / "photos.toml").read_text())["photo"]
    if args.rescore:
        trials = json.loads((args.out / "trials.json").read_text())
        for t in trials:
            t["right"] = is_right(t["answer"], photos[t["photo"]][t["name"]])
        save_json(args.out / "trials.json", trials)
        save_json(args.out / "summary.json", summary(trials))
        return

    config = load_config(args.config, fixes=args.fixes)
    images = {photo: to_jpeg(ROOT / "data" / "photos" / f"{photo}.jpg") for photo in photos}
    plans = [
        {"photo": photo, "name": name, "kind": question["kind"], "tiles": tiles, "run": run}
        for tiles in TILES
        for photo, questions in photos.items()
        for name, question in questions.items()
        for run in range(1, args.runs + 1)
    ]

    def run_trial(number, plan):
        photo, name = plan["photo"], plan["name"]
        answer = ask(engine, config, images[photo], f"{photo}_{name}", plan["tiles"])
        return {"answer": answer, "right": is_right(answer, photos[photo][name])}

    with Engine(config["engine"]) as engine:
        trials = run_trials(plans, run_trial, args.out, engine)
    save_json(args.out / "summary.json", summary(trials))


def ask(engine, config, image, line, tiles) -> str:
    microphone = Microphone()
    end = microphone.say(load_speech("photo_question", "en", line), at=2.0)
    session = run_live(
        lambda i, _: (microphone.second(i), image) if i < end + ANSWER_TIME else None,
        engine,
        Path(config["engine"]["voice"]),
        config["session"],
        finish=0.2,
        realtime=False,
        image_tiles=tiles,
    )
    return join_text(session.texts[int(end) :])


def is_right(answer: str, question: dict) -> bool:
    return re.search(question["right"], tidy(answer), re.IGNORECASE | re.DOTALL) is not None


def summary(trials: list[dict]) -> dict:
    result: dict = {}
    for t in trials:
        cell = result.setdefault(f"up to {t['tiles']} tiles", {}).setdefault(t["kind"], {"right": 0, "silent": 0, "trials": 0})
        cell["trials"] += 1
        cell["right"] += t["right"]
        cell["silent"] += not t["answer"]
    return result


if __name__ == "__main__":
    main()
