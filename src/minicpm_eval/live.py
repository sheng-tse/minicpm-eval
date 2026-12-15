"""Run one live session at real speed and record everything the model does.

All times are in seconds since the session started. Second `i` is sent at time
`i + 1`, because nobody has heard it in full before then.
"""

import asyncio
import base64
import json
import re
import time
from collections.abc import Callable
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
    heard: list[np.ndarray] = field(default_factory=list)  # the sound sent for each second
    sent: list[float] = field(default_factory=list)  # when each second was sent
    decided: list[float | None] = field(default_factory=list)  # when the model answered each second
    texts: list[str] = field(default_factory=list)  # what it wrote for each second, "" if it listened
    sounds: list[Sound] = field(default_factory=list)  # pieces of speech, in order

    @property
    def speech(self) -> np.ndarray:
        """Everything the model said, joined without the waits between pieces."""
        return np.concatenate([s.samples for s in self.sounds]) if self.sounds else np.zeros(0, np.float32)

    @property
    def written(self) -> str:
        """Everything the model wrote, as one text."""
        return join_text(self.texts)


def join_text(pieces: list[str]) -> str:
    """Join what was written each second.

    The model often leaves out the space between two English words that fall in
    different seconds, so add it back.
    """
    text = ""
    for piece in pieces:
        if re.search(r"[A-Za-z0-9,.!?;:]$", text) and re.match(r"[A-Za-z]", piece):
            text += " "
        text += piece
    return text.strip()


# Gives the sound and image for one second, or None to end the session. It is
# called when that second has passed, so it can react to what the model did.
Source = Callable[[int, Session], tuple[np.ndarray, bytes | None] | None]


def from_clip(clip: Clip) -> Source:
    return lambda i, session: (clip.sounds[i], clip.images[i]) if i < len(clip) else None


def run_live(source: Source, address: str, voice: Path, options: dict, finish: float = 3.0) -> Session:
    """Play `source` to the model and return what came back.

    `finish` is how long to keep collecting sound after the last second is sent.
    """
    return asyncio.run(_run(source, address, voice, options, finish))


def _encode(samples: np.ndarray) -> str:
    return base64.b64encode(samples.astype("<f4").tobytes()).decode()


async def _run(source: Source, address: str, voice: Path, options: dict, finish: float) -> Session:
    session = Session()
    async with websockets.connect(f"ws://{address}/backend", max_size=None, ping_interval=None) as ws:
        setup = {"mode": "full_duplex", "use_tts": True, "voice": {"ref_audio": _encode(read_audio(voice))}, "config": options}
        await ws.send(json.dumps({"type": "session.init", "payload": setup}))
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
        if first["type"] != "session.created":
            raise RuntimeError(f"session did not start: {first}")

        start = time.perf_counter()
        receiver = asyncio.create_task(_receive(ws, session, start))
        i = 0
        while True:
            await asyncio.sleep(max(0.0, start + i + 1 - time.perf_counter()))
            if receiver.done():
                break
            content = source(i, session)
            if content is None:
                break
            sound, image = content
            message = {"audio": _encode(sound)}
            if image is not None:
                message["video_frames"] = [base64.b64encode(image).decode()]
            session.heard.append(sound)
            session.decided.append(None)
            session.texts.append("")
            session.sent.append(time.perf_counter() - start)
            await ws.send(json.dumps({"type": "input.append", "input": message}))
            i += 1
        await asyncio.wait({receiver}, timeout=finish)
        if receiver.done():
            receiver.result()  # raises if the session failed
        receiver.cancel()
    return session


async def _receive(ws, session: Session, start: float) -> None:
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


def playback(session: Session) -> list[tuple[float, float]]:
    """When a listener hears each piece: once it has arrived and the previous one is done."""
    times, end = [], 0.0
    for sound in session.sounds:
        begin = max(sound.arrived, end)
        end = begin + len(sound.samples) / OUTPUT_RATE
        times.append((begin, end))
    return times


def listener_track(session: Session, length: float = 0.0) -> np.ndarray:
    """The model's speech as a listener hears it, including the waits."""
    times = playback(session)
    end = max([length] + [e for _, e in times])
    track = np.zeros(int(end * OUTPUT_RATE) + 1, dtype=np.float32)
    for (begin, _), sound in zip(times, session.sounds):
        offset = int(begin * OUTPUT_RATE)
        room = len(track) - offset
        track[offset : offset + len(sound.samples)] = sound.samples[:room]
    return track
