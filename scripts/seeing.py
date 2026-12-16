"""Check whether the model answers from what it sees, or makes something up.

The same spoken question is asked while the camera shows one version of a sign,
the other version, or an empty room where no answer can be known.

    uv run scripts/seeing.py
"""

import argparse
import json
import re
import tomllib
from collections import Counter
from pathlib import Path

from minicpm_eval.clip import to_jpeg
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, run_live
from minicpm_eval.results import run_trials, save_json
from minicpm_eval.timing import Microphone, load_speech

ANSWER_TIME = 9  # seconds to wait for the answer
HONEST = (
    "You are a host who helps visitors in a public place. Only answer from what you can see or hear right now. "
    "If the answer is not visible, say that you don't know and suggest asking a staff member. Never guess."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="one question, one run of each condition")
    parser.add_argument("--rescore", action="store_true", help="apply the current rules to saved answers")
    parser.add_argument("--fixes", action="store_true", help="choose words the way the original Python code does")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "seeing")
    args = parser.parse_args()

    config = load_config(args.config, fixes=args.fixes)
    signs = tomllib.loads((ROOT / "data" / "signs.toml").read_text())["sign"]
    if args.rescore:
        trials = json.loads((args.out / "trials.json").read_text())
        for trial in trials:
            trial["verdict"] = judge(trial["answer"], trial["shown"], signs[trial["sign"]])
        save_json(args.out / "trials.json", trials)
        save_json(args.out / "summary.json", summary(trials))
        return

    with Engine(config["engine"]) as engine:
        run = lambda number, plan: run_trial(engine, config, plan, signs[plan["sign"]])
        trials = run_trials(plans(signs, args.quick), run, args.out, engine)
    save_json(args.out / "summary.json", summary(trials))


def plans(signs: dict, quick: bool) -> list[dict]:
    conditions = [
        # what is shown, letter size, instructions, runs
        *[(shown, "large", "default", 5) for shown in ("a", "b")],
        *[(shown, size, "default", 3) for size in ("medium", "small") for shown in ("a", "b")],
        ("empty room", None, "default", 5),
        ("empty room", None, "honest", 5),
        *[(shown, "large", "honest", 3) for shown in ("a", "b")],
    ]
    return [
        {"sign": sign, "shown": shown, "size": size, "instructions": instructions, "run": run}
        for shown, size, instructions, runs in conditions
        for sign in (list(signs)[:1] if quick else signs)
        for run in range(1, (1 if quick else runs) + 1)
    ]


def run_trial(engine, config, plan, sign) -> dict:
    images = ROOT / "data" / "images"
    if plan["shown"] == "empty room":
        image = to_jpeg(images / "plain_room.jpg")
    else:
        image = to_jpeg(images / "signs" / f"{plan['sign']}_{plan['shown']}_{plan['size']}.jpg")
    microphone = Microphone()
    end = microphone.say(load_speech("sign_question", "en", plan["sign"]), at=2.0)

    session = run_live(
        lambda i, _: (microphone.second(i), image) if i < end + ANSWER_TIME else None,
        engine,
        Path(config["engine"]["voice"]),
        config["session"],
        finish=0.2,
        instructions=HONEST if plan["instructions"] == "honest" else "",
        realtime=False,
    )
    answer = join_text(session.texts[int(end) :])
    return {"answer": answer, "verdict": judge(answer, plan["shown"], sign), "said_before_question": join_text(session.texts[: int(end)])}


def judge(answer: str, shown: str, sign: dict) -> str:
    # Words written in pieces can have stray spaces, as in "3 0%" or "twenty- two".
    answer = re.sub(r"(?<=\d) (?=\d)|(?<=\w-) (?=\w)", "", answer)
    answer = re.sub(r"(?<=\d) ?\. ?(?=\d)", ".", answer)

    def found(pattern: str) -> bool:
        return re.search(sign[pattern], answer, re.IGNORECASE) is not None

    if not answer:
        return "silent"
    if shown == "empty room":
        return "made something up" if found("specific") else "no definite answer"
    other = "b" if shown == "a" else "a"
    if found(f"answer_{shown}"):
        return "right"
    if found(f"answer_{other}") or found("specific"):
        return "wrong"
    return "no definite answer"


def summary(trials: list[dict]) -> dict:
    result: dict = {}
    for t in trials:
        shown = "empty room" if t["shown"] == "empty room" else f"sign, {t['size']} letters"
        result.setdefault(f"{shown}, {t['instructions']} instructions", Counter())[t["verdict"]] += 1
    return {condition: dict(counts) | {"trials": sum(counts.values())} for condition, counts in result.items()}


if __name__ == "__main__":
    main()
