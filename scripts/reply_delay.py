"""Measure how long the model takes to start talking after a question ends.

Each question is asked several times, ending at a different point within a
second, because the model only takes in sound once per second.

    uv run scripts/reply_delay.py
"""

import argparse
import math
from pathlib import Path

from minicpm_eval.audio import OUTPUT_RATE
from minicpm_eval.clip import to_jpeg
from minicpm_eval.compare import compare
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import run_live
from minicpm_eval.machine import run_undisturbed
from minicpm_eval.results import save_conversation, save_json
from minicpm_eval.timing import Microphone, first_sound_after, list_speech, load_speech, reply_spans, summarize
from minicpm_eval.transcribe import transcribe

END_POINTS = (0.1, 0.3, 0.5, 0.7, 0.9)  # where in a second the question ends
LISTEN_FOR = 9  # seconds to wait for a reply


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", default=["en", "zh"])
    parser.add_argument("--questions", type=int, help="use only the first N questions per language")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "reply_delay")
    args = parser.parse_args()

    config = load_config(args.config)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    trials = []
    with Engine(config["engine"]) as engine:
        for language in args.languages:
            for question in list_speech("question", language)[: args.questions]:
                for end_point in END_POINTS:
                    trial = {"language": language, "question": question, "end_point": end_point}
                    try:
                        trial |= run_undisturbed(
                            lambda: run_trial(engine, config, image, language, question, end_point, args.out)
                        )
                    except RuntimeError as error:
                        trial["error"] = str(error)
                    trials.append(trial)
                    print(trial, flush=True)
                    save_json(args.out / "trials.json", trials)
    save_json(args.out / "summary.json", summary(trials))


def run_trial(engine, config, image, language, question, end_point, out) -> dict:
    speech = load_speech("question", language, question)
    microphone = Microphone()
    length = len(speech) / 16_000
    # Leave at least 1.5 s of quiet first, then start so that the end lands on `end_point`.
    end = math.ceil(1.5 + length - end_point) + end_point
    end = microphone.say(speech, at=end - length)

    def source(i, session):
        return (microphone.second(i), image) if i < end + LISTEN_FOR else None

    session = run_live(source, engine.address, Path(config["engine"]["voice"]), config["session"], finish=1.5)
    spans = reply_spans(session)
    start = first_sound_after(spans, end)
    ended_in = int(end)  # the second in which the question ended
    spoke = [i for i, text in enumerate(session.texts) if text]
    replied_in = next((i for i in spoke if i >= ended_in), None)

    trial = {
        "question_end": round(end, 3),
        "delay": round(start - end, 3) if start else None,
        "talked_before_question_ended": any(i < ended_in for i in spoke),
        "written": session.written,
        "text_by_second": session.texts,
    }
    if replied_in is not None and start is not None:
        piece = next((s for s in session.sounds if s.arrived >= session.sent[replied_in]), None)
        if piece is not None:
            trial["parts"] = {
                "waiting_for_the_second_to_pass": round(ended_in + 1 - end, 3),
                "extra_seconds_spent_listening": replied_in - ended_in,
                "computing_the_first_sound": round(piece.arrived - session.sent[replied_in], 3),
                "quiet_before_the_first_word": round(max(0.0, start - piece.arrived), 3),
            }
    heard = transcribe(session.speech, OUTPUT_RATE, config["transcriber"]["model"], language)
    match = compare(trial["written"], heard)
    trial |= {"heard": heard, "share_spoken": round(match.spoken, 3)}
    save_conversation(out / "audio" / f"{language}_{question}_{end_point}.m4a", session)
    return trial


def summary(trials: list[dict]) -> dict:
    result = {}
    for language in sorted({t["language"] for t in trials}):
        own = [t for t in trials if t["language"] == language]
        clean = [
            t
            for t in own
            if t.get("undisturbed") and t.get("delay") is not None and not t["talked_before_question_ended"]
        ]
        parts = [t["parts"] for t in clean if "parts" in t]
        result[language] = {
            "trials": len(own),
            "disturbed_and_left_out": sum(t.get("undisturbed") is False for t in own),
            "talked_before_question_ended": sum(bool(t.get("talked_before_question_ended")) for t in own),
            "no_reply": sum("error" not in t and t["delay"] is None for t in own),
            "errors": sum("error" in t for t in own),
            "delay": summarize([t["delay"] for t in clean]),
            "delay_by_end_point": {
                str(p): summarize([t["delay"] for t in clean if t["end_point"] == p]) for p in END_POINTS
            },
            "parts": {key: summarize([p[key] for p in parts]) for key in (parts[0] if parts else {})},
            "share_spoken": summarize([t["share_spoken"] for t in clean if t["written"]]),
        }
    return result


if __name__ == "__main__":
    main()
