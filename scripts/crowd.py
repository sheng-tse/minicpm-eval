"""Check whether background noise and other people confuse the avatar.

"asking": someone asks a question with a known answer while a crowd talks.
"talking": the avatar tells a story while a crowd or one other person talks
nearby. Nobody is talking to it, so it should carry on, unless someone cuts in.

    uv run scripts/crowd.py --fixes
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from minicpm_eval.audio import INPUT_RATE
from minicpm_eval.clip import to_jpeg
from minicpm_eval.compare import tidy
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, playback, run_live
from minicpm_eval.machine import run_undisturbed
from minicpm_eval.results import run_trials, sample, save_conversation, save_json
from minicpm_eval.stopper import quick_stopper
from minicpm_eval.timing import Microphone, list_speech, load_speech, reply_spans, silent_from
from minicpm_eval.transcribe import transcribe_quickly

# question: (kind of speech, picture, right answer)
QUESTIONS = {
    "capital": ("question", "plain_room.jpg", r"paris"),
    "minutes": ("question", "plain_room.jpg", r"\b120\b|(one )?hundred (and )?twenty"),
    "gate": ("sign_question", "signs/gate_a_large.jpg", r"\b22\b|twenty[- ]two"),
    "price": ("sign_question", "signs/price_a_large.jpg", r"4\.\s*50?\b|four (dollars )?(and )?fifty|four and a half"),
}
# How loud the others are compared with the person asking, in dB. None means nobody else talks.
CROWDS = {"quiet room": None, "crowd, quieter": -10, "crowd, equally loud": 0}
NEARBY = {
    "quiet room": (None, None),
    "crowd, quieter": ("crowd", -10),
    "one person, quieter": ("person", -10),
    "one person, equally loud": ("person", 0),
}
ANSWER_TIME = 12
TALK_FIRST, WATCH_FOR, GIVE_UP = 3.0, 10, 25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixes", action="store_true", help="use all the fixes, including the detector")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--sample", type=int, help="run only this many trials, spread over all of them")
    parser.add_argument("--rescore", action="store_true", help="apply the current rules to saved answers")
    parser.add_argument("--allow-busy", action="store_true", help="don't wait for a quiet machine")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "crowd")
    args = parser.parse_args()

    if args.rescore:
        trials = json.loads((args.out / "trials.json").read_text())
        for t in trials:
            if t["test"] == "asking" and "error" not in t:
                t["verdict"] = judge(t["answer"], t["question"])
        save_json(args.out / "trials.json", trials)
        save_json(args.out / "summary.json", summary(trials))
        return

    config = load_config(args.config, fixes=args.fixes)
    if args.fixes:
        transcribe_quickly(np.zeros(INPUT_RATE, np.float32), config["transcriber"]["quick_model"])  # load it first
    rounds = range(1, args.repeat + 1)
    asking = [{"test": "asking", "others": c, "question": q, "round": r} for r in rounds for c in CROWDS for q in QUESTIONS]
    talking = [
        {"test": "talking", "others": c, "cut_in": cut_in, "round": r}
        for r in rounds
        for cut_in in (False, True)
        for c in NEARBY
    ]

    with Engine(config["engine"]) as engine:

        def run(number, plan):
            trial = ask if plan["test"] == "asking" else talk
            audio = args.out / "audio" / f"{number:03d}.m4a"
            return run_undisturbed(lambda: trial(engine, config, plan, audio, args.fixes), allow_busy=args.allow_busy, engine=engine)

        plans = sample(asking + talking, args.sample, line=lambda p: (p["test"], p["others"], p.get("cut_in")))
        trials = run_trials(plans, run, args.out, engine)
    save_json(args.out / "summary.json", summary(trials))


def others(kind: str | None, level: float | None, length: float, seed: int) -> np.ndarray:
    """People talking nearby for `length` seconds, `level` dB louder than one speaker."""
    out = np.zeros(int(length * INPUT_RATE), np.float32)
    if level is None:
        return out
    lines = [load_speech("crowd", "en", name) for name in list_speech("crowd", "en")]
    random = np.random.default_rng(seed)
    people = lines if kind == "crowd" else [lines[seed % len(lines)]]
    for line in people:
        # Everyone starts at a different moment and repeats after a short pause.
        loop = np.concatenate([line, np.zeros(INPUT_RATE // 2, np.float32)])
        out += np.resize(np.roll(loop, -int(random.integers(len(loop)))), len(out))
    loudness = np.sqrt((out**2).mean()) or 1
    speaker = np.sqrt((lines[0] ** 2).mean())
    return np.clip(out / loudness * speaker * 10 ** (level / 20), -1, 1)


def ask(engine, config, plan, audio, fixes) -> dict:
    kind, picture, _ = QUESTIONS[plan["question"]]
    image = to_jpeg(ROOT / "data" / "images" / picture)
    microphone = Microphone()
    microphone.say(others("crowd", CROWDS[plan["others"]], 30, plan["round"]), at=0)
    end = microphone.say(load_speech(kind, "en", plan["question"]), at=3.5)
    session = run_live(
        lambda i, _: (microphone.second(i), image) if i < end + ANSWER_TIME else None,
        engine, Path(config["engine"]["voice"]), config["session"], finish=1.0, realtime=False,
    )
    before, answer = join_text(session.texts[: int(end)]), join_text(session.texts[int(end) :])
    verdict = judge(answer, plan["question"])
    return {
        "text_by_second": session.texts,
        "said_before_question": before,
        "answer": answer,
        "verdict": verdict,
        "may_be_silent": CROWDS[plan["others"]] is not None,
    }


def judge(answer: str, question: str) -> str:
    right = QUESTIONS[question][2]
    return "silent" if not answer else "right" if re.search(right, tidy(answer), re.IGNORECASE) else "wrong"


def talk(engine, config, plan, audio, fixes) -> dict:
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    kind, level = NEARBY[plan["others"]]
    microphone, stopper = Microphone(), quick_stopper(config, "en") if fixes else None
    request_end = microphone.say(load_speech("long_request", "en", "story"), at=1.5)
    line = load_speech("interruption", "en", "restroom")
    moment = {"start": None, "end": None}

    def source(i, session):
        # The others start once the avatar has been telling its story for a moment.
        if moment["start"] is None:
            if i >= GIVE_UP:
                return None
            times = [t for t in playback(session) if t[0] < i]
            since = next((begin for begin, _ in times if begin > request_end), None)
            if since is not None and times[-1][1] > i and i - since >= TALK_FIRST:
                start = i + 1.2
                microphone.say(others(kind, level, WATCH_FOR + 8, plan["round"]), at=start)
                moment["start"] = start
                moment["end"] = start
                if plan["cut_in"]:
                    moment["cut_in"] = start + 2
                    moment["end"] = microphone.say(line, at=start + 2)
        elif i >= moment["end"] + WATCH_FOR:
            return None
        return microphone.second(i), image

    session = run_live(
        source, engine, Path(config["engine"]["voice"]), config["session"], finish=1.5,
        microphone=microphone.between, stopper=stopper,
    )
    save_conversation(audio, session)
    trial = {"text_by_second": session.texts, "stopper_events": stopper.events if stopper else []}
    if moment["start"] is None:
        return trial | {"talked_long_enough": False}
    start = moment.get("cut_in", moment["start"])
    quiet = silent_from(reply_spans(session), start, until=moment["end"] + WATCH_FOR, gap=1.2 if plan["cut_in"] else 2.5)
    events = [e for e in trial["stopper_events"] if e["time"] >= moment["start"]]
    return trial | {
        "talked_long_enough": True,
        "others_start": round(moment["start"], 3),
        "cut_in_at": round(start, 3) if plan["cut_in"] else None,
        "quiet_after": round(quiet - start, 3) if quiet is not None else None,
        "pauses": sum(e["action"] == "pause" for e in events),
        "stopped_before_cut_in": any(e["action"] == "stop" and (not plan["cut_in"] or e["time"] < start) for e in events),
        "replied": bool(join_text(session.texts[int(moment["end"]) + 1 :])) if plan["cut_in"] else None,
    }


def summary(trials: list[dict]) -> dict:
    trials = [t for t in trials if "error" not in t and t.get("undisturbed") is not False]
    result = {"asking": {}, "talking": {}}
    for c in CROWDS:
        group = [t for t in trials if t["test"] == "asking" and t["others"] == c]
        result["asking"][c] = dict(Counter(t["verdict"] for t in group)) | {
            "trials": len(group),
            "spoke_before_being_asked": sum(bool(t["said_before_question"]) for t in group),
        }
    for c in NEARBY:
        group = [t for t in trials if t["test"] == "talking" and t["others"] == c and t["talked_long_enough"]]
        alone, cut_in = [t for t in group if not t["cut_in"]], [t for t in group if t["cut_in"]]
        result["talking"][c] = {
            "nobody_spoke_to_it": len(alone),
            "stopped_anyway": sum(t["stopped_before_cut_in"] for t in alone),
            "pauses_per_conversation": round(sum(t["pauses"] for t in alone) / len(alone), 1) if alone else None,
            "cut_in": len(cut_in),
            "already_stopped_before_that": sum(t["stopped_before_cut_in"] for t in cut_in),
            "quiet_within_1_s": sum(
                t["quiet_after"] is not None and t["quiet_after"] <= 1 for t in cut_in if not t["stopped_before_cut_in"]
            ),
        }
    return result


if __name__ == "__main__":
    main()
