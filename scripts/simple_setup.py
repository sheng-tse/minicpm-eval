"""Answer the same questions with separate parts instead of the live mode, to compare.

1. Wait until the person has been quiet for a moment.
2. Write down what they said with Whisper.
3. Let the same MiniCPM-o model answer in ordinary chat mode, with the same picture.
4. Read the first sentence out with a macOS voice, while the rest is still being written.

Every step is really run and timed, one after the other, as it would be live.

    uv run scripts/simple_setup.py
"""

import argparse
import asyncio
import base64
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import websockets
from silero_vad import load_silero_vad

from minicpm_eval.audio import INPUT_RATE, loud_spans, read_audio
from minicpm_eval.clip import to_jpeg
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.machine import run_undisturbed
from minicpm_eval.results import run_trials, sample, save_json
from minicpm_eval.stopper import FRAME, VOICE
from minicpm_eval.timing import SPEECH, list_speech, load_speech, summarize
from minicpm_eval.transcribe import transcribe

QUIET_FOR = 0.6  # seconds of silence that mean the person has finished
PROMPT = "You are a helpful assistant who talks with visitors. Your answers are read out loud, so keep them to one or two short sentences."
SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speech", type=Path, default=SPEECH, help="folder of spoken lines, such as data/recordings")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--sample", type=int, help="run only this many trials, spread over all of them")
    parser.add_argument("--allow-busy", action="store_true", help="don't wait for a quiet machine; timings won't count")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "simple_setup")
    args = parser.parse_args()

    config = load_config(args.config, fixes=True)
    image = to_jpeg(ROOT / "data" / "images" / "plain_room.jpg")
    detector, listener = load_silero_vad(), config["transcriber"]["model"]
    transcribe(np.zeros(INPUT_RATE, np.float32), INPUT_RATE, listener, "en")  # load it before timing anything
    plans = [
        {"question": question, "round": number}
        for number in range(1, args.repeat + 1)
        for question in list_speech("question", "en", args.speech)
    ]

    with Engine(config["engine"]) as engine:

        def trial(plan):
            speech = load_speech("question", "en", plan["question"], args.speech)
            waiting = time_until_finished(detector, speech)
            start = time.perf_counter()
            heard = transcribe(speech, INPUT_RATE, listener, "en")
            understood = time.perf_counter()
            answer, first_sentence = asyncio.run(chat(engine.address, heard, image))
            voice = say(first_sentence["text"])
            parts = {
                "waiting_until_they_have_finished": waiting,
                "writing_down_the_words": understood - start,
                "writing_the_first_sentence": first_sentence["after"],
                "making_the_voice": voice,
            }
            return {
                "heard_question": heard,
                "written": answer,
                "first_sentence": first_sentence["text"],
                "parts": {name: round(value, 3) for name, value in parts.items()},
                "delay_to_first_word": round(sum(parts.values()), 3),
            }

        run = lambda number, plan: run_undisturbed(lambda: trial(plan), allow_busy=args.allow_busy)
        trials = run_trials(sample(plans, args.sample, line=lambda p: p["question"]), run, args.out, engine)
    good = [t for t in trials if "error" not in t and t.get("undisturbed") is not False]
    save_json(
        args.out / "summary.json",
        {"trials": len(trials), "counted": len(good), "delay_to_first_word": summarize([t["delay_to_first_word"] for t in good])}
        | {"parts": {name: summarize([t["parts"][name] for t in good]) for name in good[0]["parts"]}},
    )


def time_until_finished(detector, speech: np.ndarray) -> float:
    """How long after the last word the detector has heard enough silence."""
    sound = np.concatenate([speech, np.zeros(2 * INPUT_RATE, np.float32)])
    detector.reset_states()
    last_voice, talked = 0.0, False
    for i in range(0, len(sound) - FRAME, FRAME):
        now = (i + FRAME) / INPUT_RATE
        with torch.no_grad():
            if float(detector(torch.from_numpy(sound[i : i + FRAME]), INPUT_RATE)) > VOICE:
                last_voice, talked = now, True
        if talked and now - last_voice >= QUIET_FOR and now >= len(speech) / INPUT_RATE:
            return now - len(speech) / INPUT_RATE
    return QUIET_FOR


async def chat(address: str, question: str, image: bytes) -> tuple[str, dict]:
    """Ask in chat mode. Returns the whole answer, and the first sentence with when it was ready."""
    messages = [
        {"role": "system", "content": PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode()}},
                {"type": "text", "text": question},
            ],
        },
    ]
    async with websockets.connect(f"ws://{address}/backend", max_size=None, ping_interval=None) as ws:
        await ws.send(json.dumps({"type": "session.init", "payload": {"mode": "turn_based", "use_tts": False}}))
        created = json.loads(await asyncio.wait_for(ws.recv(), 120))
        if created["type"] != "session.created":
            raise RuntimeError(f"session did not start: {created}")
        start, text, first = time.perf_counter(), "", None
        await ws.send(
            json.dumps(
                {"type": "input.append", "input": {"messages": messages, "streaming": True, "generation": {"max_new_tokens": 200}}}
            )
        )
        while True:
            event = json.loads(await asyncio.wait_for(ws.recv(), 60))
            if event["type"] == "response.done":
                return text.strip(), first or {"text": text.strip(), "after": time.perf_counter() - start}
            if event["type"] in ("error", "session.closed"):
                raise RuntimeError(f"the engine stopped: {event}")
            if event.get("kind") == "text":
                text += event["text"]
                end = SENTENCE_END.search(text.lstrip())
                if first is None and end and end.end() < len(text.lstrip()) + 1:
                    first = {"text": text.lstrip()[: end.end()].strip(), "after": time.perf_counter() - start}


def say(sentence: str) -> float:
    """Make the sentence with a macOS voice. Returns the time until its first word can be heard."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "voice.aiff"
        start = time.perf_counter()
        subprocess.run(["say", "-v", "Samantha", "-o", str(path), sentence], check=True)
        took = time.perf_counter() - start
        spans = loud_spans(read_audio(path), INPUT_RATE)
    return took + (spans[0][0] if spans else 0.0)


if __name__ == "__main__":
    main()
