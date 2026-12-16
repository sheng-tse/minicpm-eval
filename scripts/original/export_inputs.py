"""Save the exact sound and picture the reply test sends, so the original code can be given the same.

Run this one in the project environment:

    uv run scripts/original/export_inputs.py logs/original
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from minicpm_eval.clip import to_jpeg
from minicpm_eval.config import ROOT
from minicpm_eval.timing import SPEECH, Microphone, load_speech


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--listen-for", type=int, default=9, help="seconds after the question")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "room.jpg").write_bytes(to_jpeg(ROOT / "data" / "images" / "plain_room.jpg"))
    plans = []
    for voice, results, folder in (
        ("computer", "reply_delay", SPEECH),
        ("recorded", "reply_delay_voice", ROOT / "data" / "recordings"),
    ):
        for trial in json.loads((ROOT / "results" / results / "trials.json").read_text()):
            if trial["language"] != "en":
                continue
            speech = load_speech("question", "en", trial["question"], folder)
            length = len(speech) / 16_000
            end = math.ceil(1.5 + length - trial["end_point"]) + trial["end_point"]
            microphone = Microphone()
            end = microphone.say(speech, at=end - length)
            seconds = np.stack([microphone.second(i) for i in range(math.ceil(end + args.listen_for))])
            name = f"{voice}_{trial['question']}_{trial['end_point']}_{trial['round']}"
            np.save(out / f"{name}.npy", seconds)
            plan = {key: trial[key] for key in ("language", "question", "end_point", "round")}
            plans.append({"name": name, "voice": voice, "question_end": round(end, 3)} | plan)
    (out / "plans.json").write_text(json.dumps(plans, indent=2))
    print(f"saved {len(plans)} conversations to {out}")


if __name__ == "__main__":
    main()
