"""Measure how long the model takes to start talking after a question ends.

Each question is asked several times, ending at a different point within a
second, because the model only takes in sound once per second.

    uv run scripts/reply_delay.py
    uv run scripts/reply_delay.py --fixes --out results/reply_delay_fixed
"""

import argparse
import json
import math
from pathlib import Path

from minicpm_eval.audio import OUTPUT_RATE, read_audio
from minicpm_eval.clip import to_jpeg
from minicpm_eval.compare import compare
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import listener_track, run_live
from minicpm_eval.machine import run_undisturbed
from minicpm_eval.results import run_trials, sample, save_conversation, save_json
from minicpm_eval.stopper import quick_stopper
from minicpm_eval.timing import SPEECH, Microphone, first_sound_after, first_word_after, list_speech, load_speech, reply_spans, summarize
from minicpm_eval.transcribe import transcribe

END_POINTS = (0.1, 0.3, 0.5, 0.7, 0.9)  # where in a second the question ends


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixes", action="store_true", help="use the reference word choice and clean up the playback")
    parser.add_argument("--rescore", action="store_true", help="measure saved recordings again with the current rules")
    parser.add_argument("--languages", nargs="+", default=["en", "zh"])
    parser.add_argument("--questions", type=int, help="use only the first N questions per language")
    parser.add_argument("--speech", type=Path, default=SPEECH, help="folder of spoken lines, such as data/recordings")
    parser.add_argument("--repeat", type=int, default=1, help="how many times to run everything")
    parser.add_argument("--redo-disturbed", action="store_true", help="repeat only the saved trials that were disturbed")
    parser.add_argument("--listen-for", type=int, default=9, help="seconds to wait for the reply to finish")
    parser.add_argument("--sample", type=int, help="run only this many trials, spread over all of them")
    parser.add_argument("--allow-busy", action="store_true", help="don't wait for a quiet machine; timings won't count")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "reply_delay")
    args = parser.parse_args()

    if args.rescore:
        trials = json.loads((args.out / "trials.json").read_text())
        for t in trials:
            track = read_audio(audio_path(args.out, t), OUTPUT_RATE, channel=1)
            word = first_word_after(track, t["question_end"])
            t["delay_to_first_word"] = round(word - t["question_end"], 3) if word else None
            t["share_spoken"] = round(compare(t["written"], t["heard"]).spoken, 3)
        save_json(args.out / "trials.json", trials)
        save_json(args.out / "summary.json", summary(trials))
        return

    config = load_config(args.config, fixes=args.fixes)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    plans = [
        {"language": language, "question": question, "end_point": end_point, "round": number}
        for number in range(1, args.repeat + 1)
        for language in args.languages
        for question in list_speech("question", language, args.speech)[: args.questions]
        for end_point in END_POINTS
    ]

    def run(number, plan):
        audio = audio_path(args.out, plan)
        return run_undisturbed(lambda: run_trial(engine, config, image, plan, args.speech, audio, args.fixes, args.listen_for), allow_busy=args.allow_busy, engine=engine)

    with Engine(config["engine"]) as engine:
        trials = run_trials(sample(plans, args.sample, line=lambda p: (p["language"], p["question"])), run, args.out, engine, redo_disturbed=args.redo_disturbed, usable=lambda t: t.get("delay_to_first_word") is not None)
    save_json(args.out / "summary.json", summary(trials))


def audio_path(out: Path, plan: dict) -> Path:
    return out / "audio" / "{language}_{question}_{end_point}_{round}.m4a".format(**plan)


def run_trial(engine, config, image, plan, folder, audio, fixes=False, listen_for=9) -> dict:
    language, end_point = plan["language"], plan["end_point"]
    speech = load_speech("question", language, plan["question"], folder)
    microphone = Microphone()
    length = len(speech) / 16_000
    # Leave at least 1.5 s of quiet first, then start so that the end lands on `end_point`.
    end = math.ceil(1.5 + length - end_point) + end_point
    end = microphone.say(speech, at=end - length)

    def source(i, session):
        return (microphone.second(i), image) if i < end + listen_for else None

    session = run_live(
        source,
        engine,
        Path(config["engine"]["voice"]),
        config["session"],
        finish=1.5,
        microphone=microphone.between,
        stopper=quick_stopper(config) if fixes else None,
    )
    spans = reply_spans(session)
    word = first_word_after(listener_track(session), end)
    start = first_sound_after(spans, end)
    ended_in = int(end)  # the second in which the question ended
    spoke = [i for i, text in enumerate(session.texts) if text]
    replied_in = next((i for i in spoke if i >= ended_in), None)

    trial = {
        "question_end": round(end, 3),
        "delay": round(start - end, 3) if start else None,
        "delay_to_first_word": round(word - end, 3) if word else None,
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
    heard = transcribe(listener_track(session), OUTPUT_RATE, config["transcriber"]["model"], language)
    match = compare(trial["written"], heard)
    trial |= {"heard": heard, "share_spoken": round(match.spoken, 3)}
    save_conversation(audio, session)
    return trial


def summary(trials: list[dict]) -> dict:
    result = {}
    for language in sorted({t["language"] for t in trials}):
        own = [t for t in trials if t["language"] == language]
        clean = [
            t
            for t in own
            if t.get("undisturbed") is not False and t.get("delay") is not None and not t["talked_before_question_ended"]
        ]
        parts = [t["parts"] for t in clean if "parts" in t]
        result[language] = {
            "trials": len(own),
            "disturbed_and_left_out": sum(t.get("undisturbed") is False for t in own),
            "talked_before_question_ended": sum(bool(t.get("talked_before_question_ended")) for t in own),
            "no_reply": sum("error" not in t and t["delay"] is None for t in own),
            "errors": sum("error" in t for t in own),
            "delay": summarize([t["delay"] for t in clean]),
            "delay_to_first_word": summarize(
                [t["delay_to_first_word"] for t in clean if t.get("delay_to_first_word") is not None]
            ),
            "delay_by_end_point": {
                str(p): summarize([t["delay"] for t in clean if t["end_point"] == p]) for p in END_POINTS
            },
            "parts": {key: summarize([p[key] for p in parts]) for key in (parts[0] if parts else {})},
            "share_spoken": summarize([t["share_spoken"] for t in clean if t["written"]]),
        }
    return result


if __name__ == "__main__":
    main()
