"""Find out why the fast engine answers differently from the original code.

The engine, built with patches/extra-save-inputs-and-odds.patch, saves what it gives the
language model every second and the odds of every word. This script then

1. compares the engine's sound and picture tokens with the original's, and
2. replays the engine's words in the original, once as it is and once with each of the
   engine's inputs in place of its own, to see which input makes it end a reply early.

    OMNI_INPUTS=inputs.bin OMNI_ODDS=odds.bin uv run scripts/reply_delay.py ... --out run
    python scripts/original/compare_hearing.py logs/original run/trials.json inputs.bin odds.bin \\
        --model ~/models/MiniCPM-o-4_5 --voice voice.wav --device mps --out results/hearing/before.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from model import load, start, take_in
from PIL import Image

# Every second is <unit><image> 64 picture tokens </image> 10 sound tokens.
PICTURE, SOUND, SECOND = slice(2, 66), slice(67, 77), 77
PARTS = ("nothing", "picture", "sound", "voice sample")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="made by export_inputs.py")
    parser.add_argument("trials", type=Path, help="trials.json of the engine's run")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("odds", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--recorded", action="store_true", help="the run used recordings of a real voice")
    parser.add_argument("--swap", nargs="*", default=PARTS[1:], choices=PARTS[1:], help="inputs to swap, one at a time")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    trials = json.loads(args.trials.read_text())
    inputs, odds = read_inputs(args.inputs), read_odds(args.odds)
    # A silent conversation is tried twice, and only the second try is in trials.json.
    for i, trial in enumerate(trials):
        if trial.get("first_try_was_silent"):
            del inputs[i], odds[i]
    if not len(trials) == len(inputs) == len(odds):
        raise SystemExit(f"{len(trials)} trials, but inputs of {len(inputs)} and odds of {len(odds)} conversations")
    model = load(args.model.expanduser(), args.device, generate_audio=False)
    picture = Image.open(args.folder / "room.jpg").convert("RGB")
    swap = Swap(model)
    likeness, moments = {"picture": [], "sound": []}, []
    for part in (PARTS[0], *args.swap):
        swap.use = part
        for trial, given, words in zip(trials, inputs, odds):
            voice = "recorded" if args.recorded else "computer"
            name = f"{voice}_{trial['question']}_{trial['end_point']}_{trial['round']}"
            sounds = np.load(args.folder / f"{name}.npy")
            for step in replay(model, swap, args.voice, sounds, picture, given, words):
                moments.append({"using_the_engines": part, "conversation": name} | step)
        if part == "nothing":
            likeness = {key: [round(v, 3) for v in values] for key, values in swap.likeness.items()}
        print(f"replayed with the engine's {part}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"likeness_per_second": likeness, "moments": moments}, ensure_ascii=False, indent=1) + "\n")
    for key, values in likeness.items():
        print(f"{key} tokens point the same way: {np.mean(values):.3f} on average, {min(values):.3f} at worst")


class Swap:
    """Puts the engine's tokens in place of the original's as they are handed to the language model."""

    def __init__(self, model) -> None:
        self.use, self.given = "nothing", {}
        self.likeness = {"picture": [], "sound": []}
        self._feed = model.decoder.feed
        model.decoder.feed = self.feed

    def feed(self, tokens: torch.Tensor, return_logits: bool = False):
        part = {64: "picture", 10: "sound"}.get(len(tokens), "voice sample" if len(tokens) > 40 else None)
        theirs = self.given.get(part)
        if theirs is not None:
            if self.use == "nothing" and part in self.likeness:
                self.likeness[part].append(same_direction(tokens.float().cpu().numpy(), theirs))
            if self.use == part:
                tokens = torch.from_numpy(theirs.copy()).to(tokens.device, tokens.dtype)
        return self._feed(tokens, return_logits)


def same_direction(a: np.ndarray, b: np.ndarray) -> float:
    return float(((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)).mean())


def replay(model, swap, voice, sounds, picture, given, words):
    """Say the engine's words with the original and yield the odds of ending the reply at every step."""
    tokenizer, decoder = model.tokenizer, model.decoder
    end_of_reply, end_of_second, listen = model.turn_eos_token_id, model.chunk_eos_token_id, model.listen_token_id
    unit_end = tokenizer.convert_tokens_to_ids("</unit>")
    control = {listen, end_of_second, end_of_reply, model.speak_token_id}
    say = lambda token, **k: decoder.feed(decoder.embed_token(token), **k)

    swap.given = {"voice sample": given[0]}
    start(model, voice, speak=False)
    said, words = "", list(words)
    for i, sound in enumerate(sounds):
        if not words:
            return
        swap.given = {"picture": given[i + 1][PICTURE], "sound": given[i + 1][SOUND]}
        take_in(model, sound, picture)
        swap.given = {}
        logits = model.pending_logits
        if i < 3:  # the engine always listens at first and picks no words
            say(listen)
            say(unit_end)
            continue
        written = 0
        while words:
            engine_logits, token = words.pop(0)
            if token != listen:
                mine = logits.float().cpu().numpy()[0]
                yield {
                    "second": i,
                    "said": said[-60:],
                    "engine": round(chance(engine_logits, end_of_reply), 4),
                    "original": round(chance(mine, end_of_reply), 4),
                }
            logits, _ = say(token, return_logits=True)
            if token not in control:
                said += tokenizer.decode([token])
                written += 1
            if token in model.chunk_terminator_token_ids:
                break
            if written >= 20:
                say(end_of_second)
                break
        say(unit_end)


def chance(logits: np.ndarray, token: int) -> float:
    odds = np.exp(logits.astype(np.float64) - logits.max())
    return float(odds[token] / odds.sum())


def read_inputs(path: Path) -> list[list[np.ndarray]]:
    """For every conversation: the voice sample's tokens, then the tokens of every second."""
    raw, at, conversations = path.read_bytes(), 0, []
    while at < len(raw):
        count, width = np.frombuffer(raw, np.int32, 2, at)
        tokens = np.frombuffer(raw, np.float32, count * width, at + 8).reshape(count, width)
        at += 8 + 4 * count * width
        if count != SECOND:
            conversations.append([])
        conversations[-1].append(tokens)
    return [c for c in conversations if len(c) > 5]  # the engine warms up with a very short one


def read_odds(path: Path) -> list[list[tuple[np.ndarray, int]]]:
    """For every conversation: the logits and the chosen token of every step."""
    raw, at, conversations, before = path.read_bytes(), 0, [], None
    while at < len(raw):
        count, context = np.frombuffer(raw, np.int32, 2, at)
        logits = np.frombuffer(raw, np.float32, count, at + 8)
        at += 8 + 4 * count
        token = int(np.frombuffer(raw, np.int32, 1, at)[0])
        at += 4
        if before is None or context < before:
            conversations.append([])
        conversations[-1].append((logits, token))
        before = context
    return conversations


if __name__ == "__main__":
    main()
