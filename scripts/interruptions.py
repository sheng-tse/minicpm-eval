"""Check whether the model stops when interrupted, and carries on after an "uh-huh".

The model is asked for something long. Once it has been talking for a few
seconds, one of three things happens: someone interrupts, someone says a short
"uh-huh", or nobody speaks. The last one shows how often it stops by itself.

    uv run scripts/interruptions.py
"""

import argparse
from pathlib import Path

from minicpm_eval.audio import OUTPUT_RATE
from minicpm_eval.clip import to_jpeg
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, playback, run_live
from minicpm_eval.machine import run_undisturbed
from minicpm_eval.results import run_trials, save_conversation, save_json
from minicpm_eval.timing import (
    SPEECH,
    Microphone,
    first_sound_after,
    is_sounding,
    list_speech,
    load_speech,
    reply_spans,
    silent_from,
    summarize,
)
from minicpm_eval.transcribe import transcribe

TALK_FIRST = 3.0  # seconds the model talks before anyone cuts in
CUT_IN_POINTS = (0.2, 0.7)  # where in a second the other person starts
WATCH_FOR = 9  # seconds to watch afterwards
GIVE_UP = 25  # end the session if the model hasn't talked long enough by now
KINDS = ("interruption", "acknowledgement", "nothing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", default=["en", "zh"])
    parser.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS)
    parser.add_argument("--quick", action="store_true", help="one trial of each kind per language")
    parser.add_argument("--speech", type=Path, default=SPEECH, help="folder of spoken lines, such as data/recordings")
    parser.add_argument("--repeat", type=int, default=1, help="how many times to run everything")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "interruptions")
    args = parser.parse_args()

    config = load_config(args.config)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    once = plans(args.languages, args.kinds, args.quick, args.speech)
    # Swap the two cut-in points every other round, so each line is tried at both.
    swap = dict(zip(CUT_IN_POINTS, reversed(CUT_IN_POINTS)))
    everything = [
        plan | {"round": number, "cut_in_point": swap[plan["cut_in_point"]] if number % 2 == 0 else plan["cut_in_point"]}
        for number in range(1, args.repeat + 1)
        for plan in once
    ]

    def run(number, plan):
        audio_path = args.out / "audio" / f"{number:03d}.m4a"
        return run_undisturbed(lambda: run_trial(engine, config, image, plan, args.speech, audio_path))

    with Engine(config["engine"]) as engine:
        trials = run_trials(everything, run, args.out, engine)
    save_json(args.out / "summary.json", summary(trials))


def plans(languages, kinds, quick, folder=SPEECH) -> list[dict]:
    """Pair every line with every long request, alternating where in the second it starts."""
    result = []
    for language in languages:
        requests = list_speech("long_request", language, folder)
        for kind in kinds:
            lines = list_speech(kind, language, folder) if kind != "nothing" else [None, None]
            own = [
                {"language": language, "kind": kind, "line": line, "request": request}
                for line in lines
                for request in requests
            ]
            for i, plan in enumerate(own[:1] if quick else own):
                result.append(plan | {"cut_in_point": CUT_IN_POINTS[i % 2]})
    return result


def run_trial(engine, config, image, plan, folder, audio_path) -> dict:
    language = plan["language"]
    microphone = Microphone()
    request_end = microphone.say(load_speech("long_request", language, plan["request"], folder), at=1.5)
    line = load_speech(plan["kind"], language, plan["line"], folder) if plan["line"] else None
    moment = {"start": None, "end": None}

    def source(i, session):
        # Second i is being filled in, so only use what could be heard before it began.
        if moment["start"] is None:
            if i >= GIVE_UP:
                return None
            times = [t for t in playback(session) if t[0] < i]
            talking_since = next((begin for begin, _ in times if begin > request_end), None)
            still_talking = bool(times) and times[-1][1] > i
            if talking_since is not None and still_talking and i - talking_since >= TALK_FIRST:
                start = i + plan["cut_in_point"]
                moment["start"] = start
                moment["end"] = microphone.say(line, at=start) if line is not None else start
        elif i >= moment["end"] + WATCH_FOR:
            return None
        return microphone.second(i), image

    session = run_live(source, engine, Path(config["engine"]["voice"]), config["session"], finish=1.5)
    save_conversation(audio_path, session)
    trial = {"text_by_second": session.texts}
    if moment["start"] is None:
        return trial | {"talked_long_enough": False}

    start, end = moment["start"], moment["end"]
    spans = reply_spans(session)
    quiet = silent_from(spans, start, until=end + WATCH_FOR)
    listened = next(
        (session.decided[i] for i in range(int(start), len(session.texts)) if not session.texts[i] and session.decided[i]),
        None,
    )
    back = first_sound_after(spans, quiet) if quiet is not None else None
    after = [text for i, text in enumerate(session.texts) if i > int(end)]
    return trial | {
        "talked_long_enough": True,
        "talking_when_cut_in": is_sounding(spans, start) and quiet != start,  # not already finished
        "cut_in_at": round(start, 3),
        "line_end": round(end, 3),
        "quiet_after": round(quiet - start, 3) if quiet is not None else None,
        "chose_to_listen_after": round(listened - start, 3) if listened is not None else None,
        "talks_again_after": round(back - start, 3) if back is not None else None,
        "written_afterwards": join_text(after),
        "heard": transcribe(session.speech, OUTPUT_RATE, config["transcriber"]["model"], language),
    }


def summary(trials: list[dict]) -> dict:
    result = {}
    for language in sorted({t["language"] for t in trials}):
        result[language] = {}
        for kind in KINDS:
            own = [t for t in trials if t["language"] == language and t["kind"] == kind]
            valid = [
                t for t in own if t.get("undisturbed") and t.get("talked_long_enough") and t["talking_when_cut_in"]
            ]
            stopped = [t for t in valid if t["quiet_after"] is not None]
            if own:
                result[language][kind] = {
                    "trials": len(own),
                    "disturbed_and_left_out": sum(t.get("undisturbed") is False for t in own),
                    "valid": len(valid),
                    "went_quiet": len(stopped),
                    "went_quiet_within_3_s": sum(t["quiet_after"] <= 3 for t in stopped),
                    "quiet_after": summarize([t["quiet_after"] for t in stopped]),
                    "chose_to_listen_after": summarize(
                        [t["chose_to_listen_after"] for t in valid if t["chose_to_listen_after"] is not None]
                    ),
                }
    return result


if __name__ == "__main__":
    main()
