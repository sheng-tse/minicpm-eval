"""Play a clip to the model at real speed and save what it wrote and said.

Examples:
    uv run scripts/run_clip.py path/to/question.wav --image path/to/shop.jpg
    uv run scripts/run_clip.py path/to/numbered_files/ --runs 3 --language zh
"""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from minicpm_eval.audio import INPUT_RATE, OUTPUT_RATE, loud_spans, write_wav
from minicpm_eval.clip import load_folder, load_recording
from minicpm_eval.compare import compare
from minicpm_eval.config import DEFAULT_CONFIG, ROOT, load_config
from minicpm_eval.engine import Engine
from minicpm_eval.live import listener_track, run_live
from minicpm_eval.transcribe import transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", type=Path, help="audio file, video file, or folder of 1-second files")
    parser.add_argument("--image", type=Path, help="still picture to show during an audio file")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--tail", type=int, default=6, help="seconds of silence after the clip, so a reply can finish")
    parser.add_argument("--language", help="language Whisper should expect, such as en or zh")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "clips")
    args = parser.parse_args()

    config = load_config(args.config)
    source = load_folder(args.clip) if args.clip.is_dir() else load_recording(args.clip, args.image)
    clip = source.with_tail(args.tail)

    with Engine(config["engine"]) as engine:
        for run in range(1, args.runs + 1):
            session = run_live(clip, engine.address, Path(config["engine"]["voice"]), config["session"])
            save(session, clip, config, args.out / source.name / f"run_{run}", args.language)


def save(session, clip, config, folder: Path, language: str | None) -> None:
    heard_track = listener_track(session, length=len(clip))
    speech = np.concatenate([s.samples for s in session.sounds]) if session.sounds else np.zeros(0, np.float32)
    written = "".join(session.texts)
    heard = transcribe(speech, OUTPUT_RATE, config["transcriber"]["model"], language)
    match = compare(written, heard)
    steps = [d - s for s, d in zip(session.sent, session.decided) if d is not None]

    summary = {
        "written": written,
        "heard": heard,
        "share_spoken": round(match.spoken, 3),
        "missing": match.missing,
        "extra": match.extra,
        "seconds_of_speech": round(len(speech) / OUTPUT_RATE, 2),
        "step_seconds_median": round(statistics.median(steps), 3) if steps else None,
        "step_seconds_max": round(max(steps), 3) if steps else None,
        "speech_spans": [[round(a, 2), round(b, 2)] for a, b in loud_spans(heard_track, OUTPUT_RATE)],
        "text_by_second": session.texts,
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    write_wav(folder / "conversation.wav", side_by_side(np.concatenate(clip.sounds), heard_track), OUTPUT_RATE)

    print(f"\n{folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder}")
    print("  by second: " + " | ".join(t for t in session.texts if t))
    print(f"  heard:     {heard}")
    print(f"  spoken {match.spoken:.0%} of the text, missing {match.missing}, extra {match.extra}")
    print(f"  each second took {summary['step_seconds_median']} s (median), {summary['step_seconds_max']} s (longest)")


def side_by_side(clip_sound: np.ndarray, reply: np.ndarray) -> np.ndarray:
    """Stereo track with the clip in the left ear and the model in the right."""
    times = np.arange(len(reply)) / OUTPUT_RATE
    left = np.interp(times, np.arange(len(clip_sound)) / INPUT_RATE, clip_sound, right=0.0)
    return np.stack([left, reply], axis=1).astype(np.float32)


if __name__ == "__main__":
    main()
