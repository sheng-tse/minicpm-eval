"""Turn a recorded test conversation into a short video with captions and a timeline.

Nothing is staged: the sound is exactly what was recorded during the test, and the
captions are written from that sound.

    uv run scripts/make_clip.py results/interruptions/audio/000.m4a demo/before.mp4 --title "Without the fixes"
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import mlx_whisper
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from minicpm_eval.audio import INPUT_RATE, loud_spans, read_audio, write_wav
from minicpm_eval.config import ROOT, load_config

SIZE, RATE = (1280, 720), 25
INK, SOFT, HAIR, PAPER = "#191919", "#666666", "#dddddd", "#ffffff"
VISITOR, AVATAR = "#9a9a9a", "#257de0"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help="stereo file from a test: the visitor on the left, the avatar on the right")
    parser.add_argument("out", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--note", default="", help="one line under the title")
    parser.add_argument("--picture", type=Path, default=ROOT / "data" / "images" / "plain_room.jpg", help="what the camera showed")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, help="seconds; the default is the end of the recording")
    parser.add_argument("--mark", type=float, help="when the visitor cuts in, in seconds of the recording")
    args = parser.parse_args()

    model = load_config()["transcriber"]["model"]
    sides = [read_audio(args.recording, INPUT_RATE, channel=c) for c in (0, 1)]
    end = args.end or len(sides[0]) / INPUT_RATE
    cut = slice(int(args.start * INPUT_RATE), int(end * INPUT_RATE))
    sides = [s[cut] for s in sides]
    length = len(sides[0]) / INPUT_RATE
    spans = [loud_spans(s, INPUT_RATE) for s in sides]
    words = [spoken_words(s, model) for s in sides]
    mark = args.mark - args.start if args.mark is not None else None

    still = draw_still(args.title, args.note, args.picture, spans, length, mark)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sound = Path(tmp) / "sound.wav"
        write_wav(sound, np.clip(sides[0] + sides[1], -1, 1), INPUT_RATE)
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(RATE),
             "-i", "-", "-i", str(sound), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-c:a", "aac", "-b:a", "128k",
             "-movflags", "+faststart", "-shortest", str(args.out)],
            stdin=subprocess.PIPE,
        )  # fmt: skip
        for frame in range(int(length * RATE)):
            encoder.stdin.write(draw_moment(still, frame / RATE, spans, words, length).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("ffmpeg failed")
    print(f"{args.out}: {length:.1f} s, {args.out.stat().st_size / 1e6:.1f} MB")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def spoken_words(samples: np.ndarray, model: str) -> list[tuple[float, float, str]]:
    """Every word that can be heard, with its start and end."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "side.wav"
        write_wav(path, samples, INPUT_RATE)
        result = mlx_whisper.transcribe(
            str(path), path_or_hf_repo=model, language="en", word_timestamps=True, condition_on_previous_text=False,
            initial_prompt="Hello! This is a conversation. It has full sentences, with capital letters and punctuation.",
        )
    heard = loud_spans(samples, INPUT_RATE)
    words = [(w["start"], w["end"], w["word"]) for s in result["segments"] for w in s["words"]]
    # Whisper sometimes adds words to silence, so keep only those where something can be heard.
    return [w for w in words if any(a - 0.3 <= w[1] and w[0] <= b + 0.3 for a, b in heard)]


LANE_LEFT, LANE_RIGHT, LANES = 170, 1220, {0: 590, 1: 645}


def x_of(t: float, length: float) -> float:
    return LANE_LEFT + (LANE_RIGHT - LANE_LEFT) * t / length


def draw_still(title, note, picture, spans, length, mark) -> Image.Image:
    """Everything that doesn't change during the clip."""
    image = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((60, 40), title, font=font(40, bold=True), fill=INK)
    draw.text((60, 92), note, font=font(22), fill=SOFT)
    camera = Image.open(picture).convert("RGB")
    camera.thumbnail((440, 330))
    image.paste(camera, (60, 160))
    draw.text((60, 168 + camera.height), "What the camera sees", font=font(18), fill=SOFT)
    for lane, name in ((0, "Visitor"), (1, "Avatar")):
        draw.text((60, LANES[lane] + 4), name, font=font(22), fill=INK)
        draw.line([(LANE_LEFT, LANES[lane] + 34), (LANE_RIGHT, LANES[lane] + 34)], fill=HAIR, width=1)
    for t in range(0, int(length) + 1, 5):
        draw.text((x_of(t, length), 688), f"{t} s", font=font(16), fill=SOFT, anchor="mm")
    if mark is not None:
        x = x_of(mark, length)
        draw.line([(x, 572), (x, 679)], fill=INK, width=2)
        draw.text((x, 558), "cuts in", font=font(18), fill=INK, anchor="mm")
    return image


def draw_moment(still, now, spans, words, length) -> Image.Image:
    image = still.copy()
    draw = ImageDraw.Draw(image)
    for lane, color in ((0, VISITOR), (1, AVATAR)):
        for start, end in spans[lane]:
            if start < now:
                draw.rounded_rectangle([x_of(start, length), LANES[lane] + 2, x_of(min(end, now), length) + 2, LANES[lane] + 30], 4, fill=color)
    draw.line([(x_of(now, length), 580), (x_of(now, length), 679)], fill=SOFT, width=1)
    top = 160
    for lane, name, color in ((0, "Visitor", VISITOR), (1, "Avatar", AVATAR)):
        talking = any(a <= now <= b + 0.25 for a, b in spans[lane])
        draw.rounded_rectangle([540, top + 4, 552, top + 30], 4, fill=color if talking else HAIR)
        draw.text((566, top), name, font=font(24, bold=True), fill=INK)
        draw.text((660, top + 3), "talking" if talking else "quiet", font=font(20), fill=SOFT)
        said = latest(words[lane], spans[lane], now)
        for i, line in enumerate(wrap(draw, said, font(26), 640)[-4:]):
            draw.text((566, top + 40 + 34 * i), line, font=font(26), fill=INK)
        top += 200
    return image


def latest(words: list[tuple[float, float, str]], spans: list[tuple[float, float]], now: float, pause: float = 1.2) -> str:
    """What has been said since the last longer pause, so a new reply starts on an empty line."""
    turns: list[list[float]] = []
    for start, end in spans:
        if turns and start - turns[-1][1] <= pause:
            turns[-1][1] = end
        else:
            turns.append([start, end])
    current = max((i for i, (start, _) in enumerate(turns) if start <= now), default=None)
    if current is None:
        return ""
    # The times of single words are only roughly right, so go by the closest stretch of sound.
    distance = lambda turn, t: max(turn[0] - t, 0, t - turn[1])
    turn_of = lambda word: min(range(len(turns)), key=lambda i: distance(turns[i], word[1]))
    return "".join(word[2] for word in words if word[0] <= now and turn_of(word) == current).strip()


def wrap(draw, text: str, face, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        longer = f"{line} {word}".strip()
        if line and draw.textlength(longer, font=face) > width:
            lines.append(line)
            longer = word
        line = longer
    return lines + [line] if line else lines


if __name__ == "__main__":
    main()
