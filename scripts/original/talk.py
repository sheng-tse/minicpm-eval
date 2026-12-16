"""Hold the exported conversations with the original code, one second at a time.

It waits for every second to finish, so it doesn't have to keep up with real time.

    python scripts/original/talk.py logs/original --model ~/models/MiniCPM-o-4_5 --voice voice.wav --device mps
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile
import torch
from model import load, start, take_in
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="made by export_inputs.py")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True, help="sample of the voice to speak with")
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--text-only", action="store_true", help="don't make the voice, which is faster")
    parser.add_argument("--only", nargs="*", default=[""], help="start of the names to run")
    args = parser.parse_args()

    model = load(args.model.expanduser(), args.device, generate_audio=not args.text_only)
    picture = Image.open(args.folder / "room.jpg").convert("RGB")
    for number, plan in enumerate(json.loads((args.folder / "plans.json").read_text())):
        out = args.folder / f"{plan['name']}.json"
        if out.exists() or not plan["name"].startswith(tuple(args.only)):
            continue
        torch.manual_seed(number)
        began = time.time()
        start(model, args.voice, speak=not args.text_only)
        texts, sounds, seconds = [], [], []
        for sound in np.load(args.folder / f"{plan['name']}.npy"):
            take_in(model, sound, picture)
            reply = model.streaming_generate(prompt_wav_path=None if args.text_only else str(args.voice), max_new_speak_tokens_per_chunk=20)
            spoken = None if reply["is_listen"] else reply["audio_waveform"]
            texts.append(reply["text"])
            sounds += [] if spoken is None else [spoken]
            seconds.append(
                {
                    "listen": reply["is_listen"],
                    "end_of_turn": bool(reply["end_of_turn"]),
                    "speech_tokens": int(reply["n_tts_tokens"]),
                    "sound": 0 if spoken is None else round(len(spoken) / 24000, 2),
                }
            )
        out.write_text(json.dumps(plan | {"text_by_second": texts, "seconds": seconds}, ensure_ascii=False, indent=2))
        if sounds:
            soundfile.write(args.folder / f"{plan['name']}.wav", np.concatenate(sounds), 24000)
        print(f"{plan['name']} took {time.time() - began:.0f} s: {''.join(texts).strip()}", flush=True)


if __name__ == "__main__":
    main()
