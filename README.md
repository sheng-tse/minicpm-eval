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

   ```bash
   git clone https://github.com/tc-mb/llama.cpp-omni.git ~/github/llama.cpp-omni
   cd ~/github/llama.cpp-omni
   git checkout 76819dd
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

## Layout

| Folder | Contents |
|---|---|
| `src/minicpm_eval/` | engine control, live sessions, audio and transcript comparison |
| `scripts/` | commands to run |
| `configs/` | engine and session settings |
| `tests/` | unit tests, run with `uv run pytest` |
