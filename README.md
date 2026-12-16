# minicpm-eval

Tests that show how [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) behaves as the brain and
voice of a real-time avatar: one that sees a person, listens to them and talks back, all at the same time.

**The results are in [reports/report.pdf](reports/report.pdf).** In short: the fast engine misheard visitors, so the
avatar gave short answers and talked over people. The fixes are in `patches/`. What is left is the model's own habit of
making things up.

## Demo

Each pair plays the same recording of a visitor. The conversations come straight from the tests.

| | Without the fixes | With the fixes |
|---|---|---|
| A visitor cuts in | [interruption_before.mp4](demo/interruption_before.mp4) | [interruption_after.mp4](demo/interruption_after.mp4) |
| A visitor asks for a gift idea | [answer_before.mp4](demo/answer_before.mp4) | [answer_after.mp4](demo/answer_after.mp4) |
| A visitor asks for the restroom | [restroom_without_facts.mp4](demo/restroom_without_facts.mp4): it makes up a place | [restroom_with_facts.mp4](demo/restroom_with_facts.mp4): it was told the venue's facts |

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

   Apply the fixes in `patches/` before building. Most of them stay off until a test is run with `--fixes`, so the same
   build gives the results with and without them.

   ```bash
   REPO=$PWD
   git clone https://github.com/tc-mb/llama.cpp-omni.git ~/github/llama.cpp-omni-patched
   cd ~/github/llama.cpp-omni-patched
   git checkout 76819dd
   git apply "$REPO"/patches/0001-live-session-fixes.patch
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
| `scripts/venue.py` | Do the venue's facts stop it from making things up? | No |
| `scripts/crowd.py` | Do noise and other people confuse it? | Yes |
| `scripts/simple_setup.py` | How fast are separate listening, answering and speaking? | Yes |
| `scripts/stopper_accuracy.py` | Does the detector tell an interruption from an "uh-huh" or a passer-by? | No |

Add `--fixes` to turn on what we changed: hearing and choosing words the way the original Python code does and, in the
timed tests, a small detector that pauses the avatar when a visitor talks over it. Save those runs somewhere else, for
example `--out results/interruptions_fixed`. `scripts/run_timed_tests.sh` runs all the reply and interruption tests.

Run them with `uv run`, for example `uv run scripts/seeing.py --quick`. Results go to `results/`. The timed tests wait
until no other program is busy. The spoken lines are in `data/prompts.toml` and the signs in `data/signs.toml`.

## Comparing with the original code

`scripts/original/` holds the same conversations with the original PyTorch model, and finds out which of the engine's
inputs makes it answer differently. It needs its own environment:

```bash
uv venv --python 3.11 ~/.venvs/minicpm-original
uv pip install --python ~/.venvs/minicpm-original/bin/python -r scripts/original/requirements.txt
hf download openbmb/MiniCPM-o-4_5 --local-dir ~/models/MiniCPM-o-4_5
```

Each script explains how to run it at the top. `compare_hearing.py` also needs an engine built with
`patches/extra-save-inputs-and-odds.patch` on top of the fixes.

## Report

```bash
uv run scripts/report_numbers.py
cd reports && latexmk -pdf -outdir=build report.tex
```

The first command turns the results into the numbers and charts of the report.

## Layout

| Folder | Contents |
|---|---|
| `src/minicpm_eval/` | engine control, live sessions, audio and transcript comparison |
| `scripts/` | commands to run |
| `configs/` | engine and session settings |
| `data/` | spoken lines, signs and images used as input |
| `patches/` | fixes for the inference engine |
| `results/` | every answer and measurement, without the sound |
| `reports/` | the report |
| `demo/` | short clips made from the tests |
| `tests/` | unit tests, run with `uv run pytest` |
