"""Run one live session at real speed and record everything the model does.

All times are in seconds since the clip started playing. Second `i` of the clip
is sent at time `i + 1`, because nobody has heard it in full before then.
"""

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import websockets

from .audio import OUTPUT_RATE, read_audio
from .clip import Clip


@dataclass
class Sound:
    arrived: float
    samples: np.ndarray


@dataclass
class Session:
    sent: list[float] = field(default_factory=list)  # when each second was sent
    decided: list[float | None] = field(default_factory=list)  # when the model answered each second
    texts: list[str] = field(default_factory=list)  # what it wrote for each second, "" if it listened
    sounds: list[Sound] = field(default_factory=list)


def run_live(clip: Clip, address: str, voice: Path, options: dict, finish: float = 3.0) -> Session:
    """Play `clip` to the model and return what came back.

    `finish` is how long to keep collecting sound after the last second is sent.
    """
    return asyncio.run(_run(clip, address, voice, options, finish))


def _encode(samples: np.ndarray) -> str:
    return base64.b64encode(samples.astype("<f4").tobytes()).decode()


async def _run(clip: Clip, address: str, voice: Path, options: dict, finish: float) -> Session:
    session = Session(decided=[None] * len(clip), texts=[""] * len(clip))
    messages = []
    for sound, image in zip(clip.sounds, clip.images):
        content = {"audio": _encode(sound)}
        if image is not None:
            content["video_frames"] = [base64.b64encode(image).decode()]
        messages.append(json.dumps({"type": "input.append", "input": content}))

    async with websockets.connect(f"ws://{address}/backend", max_size=None, ping_interval=None) as ws:
        setup = {"mode": "full_duplex", "use_tts": True, "voice": {"ref_audio": _encode(read_audio(voice))}, "config": options}
        await ws.send(json.dumps({"type": "session.init", "payload": setup}))
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
        if first["type"] != "session.created":
            raise RuntimeError(f"session did not start: {first}")

        start = time.perf_counter()

        async def receive() -> None:
            async for raw in ws:
                now = time.perf_counter() - start
                event = json.loads(raw)
                if event["type"] == "session.closed":
                    raise RuntimeError(f"session closed early: {event.get('reason')}")
                if event.get("kind") == "audio":
                    samples = np.frombuffer(base64.b64decode(event["audio"]), dtype="<f4")
                    session.sounds.append(Sound(now, samples))
                    continue
                # Reply ids end in the number of the second they answer, starting at 1.
                second = int(event["response_id"].rsplit("_", 1)[1]) - 1
                if session.decided[second] is None:
                    session.decided[second] = now
                if event.get("kind") == "text":
                    session.texts[second] += event["text"]

        receiver = asyncio.create_task(receive())
        for i, message in enumerate(messages):
            await asyncio.sleep(max(0.0, start + i + 1 - time.perf_counter()))
            if receiver.done():
                break
            session.sent.append(time.perf_counter() - start)
            await ws.send(message)
        await asyncio.wait({receiver}, timeout=finish)
        if receiver.done():
            receiver.result()  # raises if the session failed
        receiver.cancel()
    return session


def listener_track(session: Session, length: float) -> np.ndarray:
    """Rebuild what a listener hears: each piece plays once it has arrived and the previous one is done."""
    end = 0.0
    placed = []
    for sound in session.sounds:
        begin = max(sound.arrived, end)
        placed.append((begin, sound.samples))
        end = begin + len(sound.samples) / OUTPUT_RATE
    track = np.zeros(int(max(length, end) * OUTPUT_RATE) + 1, dtype=np.float32)
    for begin, samples in placed:
        offset = int(begin * OUTPUT_RATE)
        track[offset : offset + len(samples)] = samples[: len(track) - offset]
    return track
