"""Check whether the model stops when interrupted, and carries on after an "uh-huh".

The model is asked for something long. Once it has been talking for a few
seconds, one of three things happens: someone interrupts, someone says a short
"uh-huh", or nobody speaks. The last one shows how often it stops by itself.

    uv run scripts/interruptions.py
    uv run scripts/interruptions.py --fixes --out results/interruptions_fixed
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from minicpm_eval.audio import INPUT_RATE, OUTPUT_RATE, loud_spans, read_audio
from minicpm_eval.clip import to_jpeg
from minicpm_eval.compare import split_words
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import join_text, listener_track, playback, run_live
from minicpm_eval.machine import run_undisturbed
from minicpm_eval.stopper import quick_stopper
from minicpm_eval.results import run_trials, sample, save_conversation, save_json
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
from minicpm_eval.transcribe import transcribe, transcribe_quickly

TALK_FIRST = 3.0  # seconds the model talks before anyone cuts in
CUT_IN_POINTS = (0.2, 0.7)  # where in a second the other person starts
WATCH_FOR = 9  # seconds to watch afterwards
GIVE_UP = 25  # end the session if the model hasn't talked long enough by now
RESTROOM = re.compile(r"restroom|bathroom|toilet|washroom|洗手间|卫生间|厕所", re.IGNORECASE)
# How long a silence has to be to count as going quiet. After "uh-huh" the avatar may
# pause for a moment and carry on, which is fine.
SILENCE = {"interruption": 1.2, "acknowledgement": 2.5, "nothing": 2.5}
KINDS = ("interruption", "acknowledgement", "nothing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rescore", action="store_true", help="measure saved recordings again with the current rules")
    parser.add_argument("--languages", nargs="+", default=["en", "zh"])
    parser.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS)
    parser.add_argument("--fixes", action="store_true", help="use all the fixes, including a small detector that pauses and stops the speech")
    parser.add_argument("--quick", action="store_true", help="one trial of each kind per language")
    parser.add_argument("--speech", type=Path, default=SPEECH, help="folder of spoken lines, such as data/recordings")
    parser.add_argument("--repeat", type=int, default=1, help="how many times to run everything")
    parser.add_argument("--redo-disturbed", action="store_true", help="repeat only the saved trials that were disturbed")
    parser.add_argument("--sample", type=int, help="run only this many trials, spread over all of them")
    parser.add_argument("--allow-busy", action="store_true", help="don't wait for a quiet machine; timings won't count")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "interruptions")
    args = parser.parse_args()

    if args.rescore:
        trials = json.loads((args.out / "trials.json").read_text())
        for number, t in enumerate(trials):
            if t.get("cut_in_at") is not None:
                track = read_audio(args.out / "audio" / f"{number:03d}.m4a", OUTPUT_RATE, channel=1)
                t |= measure(loud_spans(track, OUTPUT_RATE), t["kind"], t["cut_in_at"], t["line_end"], paused=bool(t.get("stopper_events")))
                t["answered"] = answered(t["line"], join_text(t["text_by_second"][int(t["line_end"]) :]))
                t["went_back_to_old_reply"] = went_back(t["text_by_second"], t["cut_in_at"])
                t["replied"] = replied(t["text_by_second"], t["cut_in_at"])
        save_json(args.out / "trials.json", trials)
        save_json(args.out / "summary.json", summary(trials))
        return

    config = load_config(args.config, fixes=args.fixes)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    once = plans(args.languages, args.kinds, args.quick, args.speech)
    # Swap the two cut-in points every other round, so each line is tried at both.
    swap = dict(zip(CUT_IN_POINTS, reversed(CUT_IN_POINTS)))
    everything = [
        plan | {"round": number, "cut_in_point": swap[plan["cut_in_point"]] if number % 2 == 0 else plan["cut_in_point"]}
        for number in range(1, args.repeat + 1)
        for plan in once
    ]

    quick_model = config["transcriber"]["quick_model"]
    if args.fixes:
        transcribe_quickly(np.zeros(INPUT_RATE, np.float32), quick_model)  # load it before the first session

    def run(number, plan):
        audio_path = args.out / "audio" / f"{number:03d}.m4a"

        def trial():
            stopper = quick_stopper(config, plan["language"]) if args.fixes else None
            return run_trial(engine, config, image, plan, args.speech, audio_path, stopper)

        # Sometimes the model says one sentence and is done, so there is nothing to
        # interrupt. Nobody has cut in yet at that point, so trying again is fair.
        for attempt in range(1, 6):
            result = run_undisturbed(trial, allow_busy=args.allow_busy, engine=engine)
            if result["talked_long_enough"]:
                break
        return result | {"attempts_until_it_talked_long_enough": attempt}

    with Engine(config["engine"]) as engine:
        trials = run_trials(sample(everything, args.sample, line=lambda p: (p["language"], p["kind"], p["line"])), run, args.out, engine, redo_disturbed=args.redo_disturbed, usable=lambda t: t.get("talking_when_cut_in", False))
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


def run_trial(engine, config, image, plan, folder, audio_path, stopper=None) -> dict:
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
                # This runs at time i + 1, so the next second is the first that can still change.
                start = i + 1 + plan["cut_in_point"]
                moment["start"] = start
                moment["end"] = microphone.say(line, at=start) if line is not None else start
        elif i >= moment["end"] + WATCH_FOR:
            return None
        return microphone.second(i), image

    session = run_live(
        source,
        engine,
        Path(config["engine"]["voice"]),
        config["session"],
        finish=1.5,
        microphone=microphone.between,
        stopper=stopper,
    )
    save_conversation(audio_path, session)
    trial = {"text_by_second": session.texts}
    if stopper is not None:
        trial["stopper_events"] = stopper.events
    if moment["start"] is None:
        return trial | {"talked_long_enough": False}

    start, end = moment["start"], moment["end"]
    listened = next(
        (session.decided[i] for i in range(int(start), len(session.texts)) if not session.texts[i] and session.decided[i]),
        None,
    )
    after = session.texts[int(end) :]
    return trial | {
        "talked_long_enough": True,
        "cut_in_at": round(start, 3),
        "line_end": round(end, 3),
        "chose_to_listen_after": round(listened - start, 3) if listened is not None else None,
        "written_afterwards": join_text(after),
        # Only the restroom line asks something, so only there can we tell if it was answered.
        "answered": answered(plan["line"], join_text(after)),
        "went_back_to_old_reply": went_back(session.texts, start),
        "replied": replied(session.texts, start),
        **measure(reply_spans(session), plan["kind"], start, end, paused=bool(stopper and stopper.events)),
        "heard": transcribe(session.speech, OUTPUT_RATE, config["transcriber"]["model"], language),
        "old_words_first": old_words_first(session, start, config["transcriber"]["model"], language),
    }


def old_words_first(session, start: float, model: str, language: str) -> bool | None:
    """Whether the new reply begins with words left over from the old one. None if there is no new reply."""
    if not replied(session.texts, start):
        return None
    track = listener_track(session)
    later = first_sound_after(loud_spans(track, OUTPUT_RATE), start + 1)
    if later is None:
        return None
    heard = transcribe(track[int(max(0, later - 0.2) * OUTPUT_RATE) :], OUTPUT_RATE, model, language)
    return not starts_like(heard, join_text(session.texts[int(start) + 2 :]))


def starts_like(heard: str, written: str) -> bool:
    """Whether the first words heard are the first words written, allowing for one misheard word."""
    first, wanted = split_words(heard)[:4], split_words(written)[:12]
    return sum(word in wanted for word in first) >= max(1, len(first) - 1)


def went_back(texts: list[str], start: float) -> bool:
    """Whether the model kept writing the same reply after someone cut in at `start`.

    It has let go of the old reply once it listens for at least a second.
    """
    later = texts[int(start) + 1 :]
    first_quiet = next((i for i, text in enumerate(later) if not text), len(later))
    return first_quiet > 3


def replied(texts: list[str], start: float) -> bool:
    """Whether the model let go of its old reply and then said something new."""
    later = texts[int(start) + 1 :]
    first_quiet = next((i for i, text in enumerate(later) if not text), len(later))
    return not went_back(texts, start) and any(later[first_quiet:])


def answered(line: str | None, written: str) -> bool | None:
    return bool(RESTROOM.search(written)) if line == "restroom" else None


def measure(spans, kind, start, end, paused=False) -> dict:
    """When the model went quiet after someone started talking at `start`, in seconds from then.

    `paused` means the detector paused it, which only happens while it is talking.
    """
    quiet = silent_from(spans, start, until=end + WATCH_FOR, gap=SILENCE[kind])
    back = first_sound_after(spans, quiet) if quiet is not None else None
    return {
        # It must not have finished already. The detector only pauses it when there is more to say.
        "talking_when_cut_in": paused or (is_sounding(spans, start) and quiet != start),
        "quiet_after": round(quiet - start, 3) if quiet is not None else None,
        "talks_again_after": round(back - start, 3) if back is not None else None,
    }


def summary(trials: list[dict]) -> dict:
    result = {}
    for language in sorted({t["language"] for t in trials}):
        result[language] = {}
        for kind in KINDS:
            own = [t for t in trials if t["language"] == language and t["kind"] == kind]
            valid = [
                t for t in own if t.get("undisturbed") is not False and t.get("talked_long_enough") and t["talking_when_cut_in"]
            ]
            stopped = [t for t in valid if t["quiet_after"] is not None]
            asked = [t for t in valid if t.get("answered") is not None]
            if own:
                result[language][kind] = {
                    "trials": len(own),
                    "disturbed_and_left_out": sum(t.get("undisturbed") is False for t in own),
                    "valid": len(valid),
                    "went_quiet": len(stopped),
                    "went_quiet_within_1_s_and_let_go": sum(
                        t["quiet_after"] <= 1 and not t.get("went_back_to_old_reply") for t in stopped
                    ),
                    "went_quiet_within_3_s": sum(t["quiet_after"] <= 3 for t in stopped),
                    "replied": sum(t.get("replied", False) for t in valid),
                "started_with_old_words": sum(bool(t.get("old_words_first")) for t in valid),
                    "replied_to_restroom_line": f"{sum(t.get('replied', False) for t in asked)} of {len(asked)}",
                    "answered": f"{sum(t['answered'] for t in asked)} of {len(asked)}",
                    "quiet_after": summarize([t["quiet_after"] for t in stopped]),
                    "chose_to_listen_after": summarize(
                        [t["chose_to_listen_after"] for t in valid if t["chose_to_listen_after"] is not None]
                    ),
                }
    return result


if __name__ == "__main__":
    main()
