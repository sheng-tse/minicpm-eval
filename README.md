# minicpm-eval

Tests that show how [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) behaves as the brain and
voice of a real-time avatar: one that sees a person, listens to them and talks back, all at the same time.

## Setup

You need a Mac with Apple silicon, [uv](https://docs.astral.sh/uv/), CMake and ffmpeg.

1. Download the model (8.9 GB).

   ```bash
   hf download openbmb/MiniCPM-o-4_5-gguf \
     --include "MiniCPM-o-4_5-Q4_K_M.gguf" \
     --include "audio/*" --include "tts/*" \
     --include "token2wav-gguf/*" --include "vision/*.gguf" \
     --local-dir ~/models/MiniCPM-o-4_5-gguf
   ```

2. Build the inference engine, [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni). The tests were written
   against commit `76819dd`.

   Apply the fix in `patches/` before building. Without it, the engine sometimes loses the last words of a second or
   gives no answer at all.

   ```bash
   REPO=$PWD
   git clone https://github.com/tc-mb/llama.cpp-omni.git ~/github/llama.cpp-omni-patched
   cd ~/github/llama.cpp-omni-patched
   git checkout 76819dd
   git apply "$REPO"/patches/*.patch
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target llama-omni-server -j 10
   ```

3. Install the Python packages from this folder.

   ```bash
   uv sync
   ```

If the model or engine is somewhere else, change the paths in `configs/engine.toml`.

## Run a clip

```bash
uv run scripts/run_clip.py question.wav --image shop.jpg --runs 3 --language en
```

The script starts the engine, plays the clip at real speed and stops the engine when it is done. A clip can be an
audio file, a video, or a folder of numbered 1-second files. Each run saves two files under `results/clips/`:

- `summary.json`: what the model wrote each second, what it was heard saying, which words went missing, and timings
- `conversation.wav`: the clip in the left ear and the model in the right, timed as a listener would hear them

Answers vary between runs because the model samples its words, so use several runs before drawing conclusions.
The first run also downloads the Whisper model used for transcripts.

## Tests

| Command | Question it answers | Needs a quiet machine |
|---|---|---|
| `scripts/reply_delay.py` | How long until it starts talking after a question? | Yes |
| `scripts/interruptions.py` | How long until it goes quiet when interrupted? | Yes |
| `scripts/turn_choices.py` | Does it choose to stop when someone speaks? | No |
| `scripts/seeing.py` | Does it answer from what it sees, or make something up? | No |
| `scripts/memory.py` | How long does it remember a name? | No |

Add `--fixes` to any of them to turn on what we changed: choosing words the way the original Python code does and, in
the two timed tests, a small detector that pauses the avatar when someone talks over it. Save those runs somewhere
else, for example `--out results/interruptions_fixed`.

Run them with `uv run`, for example `uv run scripts/seeing.py --quick`. Results go to `results/`. The timed tests wait
until no other program is busy. The spoken lines are in `data/prompts.toml` and the signs in `data/signs.toml`.

## Layout

| Folder | Contents |
|---|---|
| `src/minicpm_eval/` | engine control, live sessions, audio and transcript comparison |
| `scripts/` | commands to run |
| `configs/` | engine and session settings |
| `data/` | spoken lines, signs and images used as input |
| `patches/` | fixes for the inference engine |
| `tests/` | unit tests, run with `uv run pytest` |
