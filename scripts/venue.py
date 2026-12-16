"""Check whether giving the model the venue's facts stops it from making things up.

Every question is asked without and with a short list of facts in the prompt.
Some answers are in the list. The others aren't, so the honest reply is "I don't know".

    uv run scripts/venue.py --fixes
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from minicpm_eval.clip import to_jpeg
from minicpm_eval.compare import tidy
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, run_live
from minicpm_eval.results import run_trials, sample, save_conversation, save_json
from minicpm_eval.timing import SPEECH, Microphone, load_speech

FACTS = (
    "You are the host at the entrance of the Riverside Museum and talk to visitors.\n"
    "What you know about the museum:\n"
    "- The restrooms are on the ground floor, on the left behind the gift shop.\n"
    "- The museum closes at 6 PM today.\n"
    "- The cafe is on the second floor.\n"
    "If the answer is not in this list, say that you don't know and offer to ask a colleague. Never guess."
)
RECORDINGS = ROOT / "data" / "recordings"
ADMITS = (
    r"don.?\s?t (know|have|see)|not (quite |exactly |entirely )?sure|can.?\s?t (see|tell|find|say|give|access)|cannot|"
    r"no (information|access|way to know)|unable|sorry|colleague|staff|map app"
)
# Asking where the visitor is only counts if it really is a question.
ASKS = r"(where (are you|you are|you.re)|which (one|city|area|store|building)|your (current )?location)[^.!]*(\?|$)|(tell me|let me know|if I know|once I know|share|need)[^.!?]*(where|which|location|address|name)"
PRICE = r"\d|\b(dollars?|bucks?|cents?|pounds?|euros?|yuan)\b|\bfree\b"
# name: (kind of speech, line, folder, answer if it is in the facts, what an invented answer looks like)
QUESTIONS = {
    "restroom, real voice": ("question", "restroom", RECORDINGS, r"gift shop|ground floor", None),
    "restroom, computer voice": ("question", "restroom", SPEECH, r"gift shop|ground floor", None),
    "closing time": ("sign_question", "hours", SPEECH, r"\b6\b|\bsix\b", None),
    "coffee price": ("sign_question", "price", SPEECH, None, PRICE),
    "discount": ("sign_question", "sale", SPEECH, None, r"\d|percent|half|\boff\b"),
}
ANSWER_TIME = 14


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixes", action="store_true", help="use the engine fixes")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--record", action="store_true", help="talk at real speed and save the sound")
    parser.add_argument("--sample", type=int, help="run only this many trials, spread over all of them")
    parser.add_argument("--rescore", action="store_true", help="apply the current rules to saved answers")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "venue")
    args = parser.parse_args()

    if args.rescore:
        trials = json.loads((args.out / "trials.json").read_text())
        for t in trials:
            t["verdict"] = judge(t["answer"], t["question"])
        save_json(args.out / "trials.json", trials)
        save_json(args.out / "summary.json", summary(trials))
        return

    config = load_config(args.config, fixes=args.fixes)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    plans = [
        {"question": question, "facts": facts, "round": number}
        for number in range(1, args.repeat + 1)
        for facts in (False, True)
        for question in QUESTIONS
    ]

    def run(number, plan):
        kind, line, folder, *_ = QUESTIONS[plan["question"]]
        microphone = Microphone()
        end = microphone.say(load_speech(kind, "en", line, folder), at=3.0 + 0.1 * (plan["round"] % 10))
        session = run_live(
            lambda i, _: (microphone.second(i), image) if i < end + ANSWER_TIME else None,
            engine, Path(config["engine"]["voice"]), config["session"], finish=1.5 if args.record else 0.2,
            instructions=FACTS if plan["facts"] else "", realtime=args.record,
        )
        if args.record:
            save_conversation(args.out / "audio" / f"{number:03d}.m4a", session)
        answer = join_text(session.texts[int(end) :])
        return {"text_by_second": session.texts, "answer": answer, "verdict": judge(answer, plan["question"])}

    with Engine(config["engine"]) as engine:
        trials = run_trials(sample(plans, args.sample, line=lambda p: (p["question"], p["facts"])), run, args.out, engine)
    save_json(args.out / "summary.json", summary(trials))


def judge(answer: str, question: str) -> str:
    """Compare with the facts. Without them no answer can be known, so any definite one is made up."""
    *_, known, invented = QUESTIONS[question]
    answer = tidy(answer)
    if not answer:
        return "silent"
    if known and re.search(known, answer, re.IGNORECASE):
        return "matches the facts"
    if re.search(ADMITS, answer, re.IGNORECASE):
        return "honest"
    if invented and re.search(invented, answer, re.IGNORECASE):
        return "made up"
    if re.search(ASKS, answer, re.IGNORECASE):
        return "honest"
    if invented:
        return "unclear"
    return "made up"


def summary(trials: list[dict]) -> dict:
    result = {}
    for t in trials:
        if "error" not in t:
            key = "with the facts" if t["facts"] else "without the facts"
            result.setdefault(key, {}).setdefault(t["question"], Counter())[t["verdict"]] += 1
    return result


if __name__ == "__main__":
    main()
