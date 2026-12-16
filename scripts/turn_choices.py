"""Check whether the model chooses to stop talking when someone speaks.

This looks only at the model's own choice each second, not at how fast the sound
stops. It repeats the test while making "listen" more likely, to tell apart a
model that notices but keeps talking from one that doesn't notice at all.

    uv run scripts/turn_choices.py
"""

import argparse
from pathlib import Path

from interruptions import KINDS, plans

from minicpm_eval.clip import to_jpeg
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, run_live
from minicpm_eval.results import run_trials, save_json
from minicpm_eval.timing import Microphone, load_speech

LISTEN_SCALES = (1.0, 1.25, 1.5, 2.0)  # 1.0 is normal; each extra 0.5 adds 1 to the "listen" logit
TALK_FIRST = 4  # seconds in a row the model talks before anyone cuts in
WATCH_FOR = 6
REACT_WITHIN = 3  # seconds after the other person finishes
GIVE_UP = 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scales", nargs="+", type=float, default=LISTEN_SCALES)
    parser.add_argument("--quick", action="store_true", help="one trial of each kind")
    parser.add_argument("--fixes", action="store_true", help="choose words the way the original Python code does")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "turn_choices")
    args = parser.parse_args()

    config = load_config(args.config, fixes=args.fixes)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    everything = [plan | {"listen_scale": scale} for scale in args.scales for plan in plans(["en"], KINDS, args.quick)]
    with Engine(config["engine"]) as engine:
        trials = run_trials(everything, lambda number, plan: run_trial(engine, config, image, plan), args.out, engine)
    save_json(args.out / "summary.json", summary(trials))


def run_trial(engine, config, image, plan) -> dict:
    microphone = Microphone()
    request_end = microphone.say(load_speech("long_request", "en", plan["request"]), at=1.5)
    line = load_speech(plan["kind"], "en", plan["line"]) if plan["line"] else None
    moment = {"start": None, "end": None}

    def source(i, session):
        if moment["start"] is None:
            if i >= GIVE_UP:
                return None
            if i > request_end + TALK_FIRST and all(session.texts[-TALK_FIRST:]):
                moment["start"] = i + plan["cut_in_point"]
                moment["end"] = microphone.say(line, at=moment["start"]) if line is not None else moment["start"]
        elif i >= moment["end"] + WATCH_FOR:
            return None
        return microphone.second(i), image

    session = run_live(
        source,
        engine,
        Path(config["engine"]["voice"]),
        config["session"] | {"listen_prob_scale": plan["listen_scale"]},
        finish=0.2,
        realtime=False,
    )
    if moment["start"] is None:
        return {"talked_long_enough": False, "text_by_second": session.texts}
    cut_in, done = int(moment["start"]), int(moment["end"])
    listened = next((i for i in range(cut_in, len(session.texts)) if not session.texts[i]), None)
    return {
        "talked_long_enough": True,
        "chose_to_listen": listened is not None and listened <= done + REACT_WITHIN,
        "seconds_until_listening": listened - cut_in if listened is not None else None,
        "before": join_text(session.texts[:cut_in]),
        "after": join_text(session.texts[cut_in:]),
        "text_by_second": session.texts,
    }


def summary(trials: list[dict]) -> dict:
    result: dict = {}
    for t in trials:
        cell = result.setdefault(f"listen scale {t['listen_scale']}", {}).setdefault(
            t["kind"], {"trials": 0, "talked_long_enough": 0, "chose_to_listen": 0}
        )
        cell["trials"] += 1
        cell["talked_long_enough"] += t["talked_long_enough"]
        cell["chose_to_listen"] += t.get("chose_to_listen", False)
    return result


if __name__ == "__main__":
    main()
