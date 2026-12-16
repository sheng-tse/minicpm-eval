"""Run one live session at real speed and record everything the model does.

All times are in seconds since the session started. Second `i` is sent at time
`i + 1`, because nobody has heard it in full before then.

Tests that only look at the words can turn off `realtime`. Each second is then
sent as soon as the model has decided on the previous one, so a busy machine
can't change what it writes. The sound from such a session is not usable.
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

from .audio import OUTPUT_RATE, read_audio, skip_opening_noise
from .clip import Clip
from .engine import Engine
from .player import Player
from .stopper import Stopper


class EngineStuck(RuntimeError):
    """The engine refuses new sessions or stopped answering."""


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
    player: Player | None = None  # what was played, if something could pause or stop it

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
    different seconds, so add it back. Digits stay together, because a number
    can be split across two seconds.
    """
    text = ""
    for piece in pieces:
        after_word = re.search(r"[A-Za-z0-9,.!?;:]$", text) and re.match(r"[A-Za-z]", piece)
        before_number = re.search(r"[A-Za-z]$", text) and re.match(r"\d", piece)
        if after_word or before_number:
            text += " "
        text += piece
    return text.strip()


# Gives the sound and image for one second, or None to end the session. It is
# called when that second has passed, so it can react to what the model did.
Source = Callable[[int, Session], tuple[np.ndarray, bytes | None] | None]


def from_clip(clip: Clip) -> Source:
    return lambda i, session: (clip.sounds[i], clip.images[i]) if i < len(clip) else None


def run_live(
    source: Source,
    engine: Engine,
    voice: Path,
    options: dict,
    finish: float = 3.0,
    instructions: str = "",
    realtime: bool = True,
    image_tiles: int | None = None,
    microphone: Callable[[float, float], np.ndarray] | None = None,
    stopper: Stopper | None = None,
) -> Session:
    """Play `source` to the model and return what came back.

    `finish` is how long to keep collecting sound after the last second is sent.
    `instructions` are added to the system prompt. `image_tiles` lets the engine
    cut an image into up to that many tiles, which shows more detail but uses
    more of the context.

    `stopper` can pause or stop the model's speech when someone talks over it. It
    hears `microphone(start, end)` as it happens, not once per second.
    """
    setup = {"mode": "full_duplex", "use_tts": True, "voice": {"ref_audio": _encode(read_audio(voice))}, "config": options}
    if instructions:
        # The engine puts this right after the voice sample, so it has to close that part itself.
        setup["system_prompt"] = f"<|audio_end|>{instructions}<|im_end|>\n"
    try:
        return asyncio.run(_run(source, engine.address, setup, finish, realtime, image_tiles, microphone, stopper))
    except (websockets.WebSocketException, OSError) as error:
        raise EngineStuck(f"lost the engine: {error}") from error


def _encode(samples: np.ndarray) -> str:
    return base64.b64encode(samples.astype("<f4").tobytes()).decode()


async def _run(
    source: Source,
    address: str,
    setup: dict,
    finish: float,
    realtime: bool,
    image_tiles: int | None,
    microphone: Callable[[float, float], np.ndarray] | None,
    stopper: Stopper | None,
) -> Session:
    session = Session()
    async with websockets.connect(f"ws://{address}/backend", max_size=None, ping_interval=None) as ws:
        await ws.send(json.dumps({"type": "session.init", "payload": setup}))
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
        if first["type"] != "session.created":
            raise EngineStuck(f"session did not start: {first}")

        start = time.perf_counter()
        receiver = asyncio.create_task(_receive(ws, session, start))
        guard = None
        if stopper is not None:
            session.player = Player()
            guard = asyncio.create_task(_guard(session, stopper, microphone, start))
        i = 0
        while True:
            if realtime:
                await asyncio.sleep(max(0.0, start + i + 1 - time.perf_counter()))
            elif i > 0:
                await _until_decided(session, i - 1, receiver)
            if receiver.done():
                break
            content = source(i, session)
            if content is None:
                break
            sound, image = content
            message = {"audio": _encode(sound)}
            if image is not None:
                message["video_frames"] = [base64.b64encode(image).decode()]
                if image_tiles is not None:
                    message["max_slice_nums"] = image_tiles
            if stopper is not None and stopper.state == "stopped" and stopper.person_talking:
                message["hints"] = {"force_listen": True}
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
        if guard is not None:
            if guard.done():
                guard.result()  # raises if it failed
            guard.cancel()
    return session


async def _guard(session: Session, stopper: Stopper, microphone, start: float, every: float = 0.05) -> None:
    """Run the loudspeaker and let `stopper` control it while the session goes on.

    This also leaves out the noise the engine makes at the start of a reply.
    """
    player, queued, time_heard = session.player, 0, 0.0
    waiting_for_new_reply = False
    stopped_at = 0
    spoken_text = 0  # how much text belongs to replies that have already been played
    while True:
        await asyncio.sleep(max(0.0, start + time_heard + every - time.perf_counter()))
        now = time.perf_counter() - start
        player.advance(now)

        if waiting_for_new_reply:
            # Speech from the old reply can still arrive. Keep only what follows new text.
            fresh = next((t for t, text in zip(session.decided[stopped_at:], session.texts[stopped_at:]) if text), None)
            while queued < len(session.sounds) and (fresh is None or session.sounds[queued].arrived < fresh + 0.2):
                queued += 1
            waiting_for_new_reply = queued == len(session.sounds)
        while not waiting_for_new_reply and queued < len(session.sounds):
            samples = session.sounds[queued].samples
            queued += 1
            if not player.is_talking():  # a new reply starts here
                written = sum(map(len, session.texts))
                if written == spoken_text:
                    continue  # the model sometimes "speaks" without any words, which is only noise
                samples = skip_opening_noise(samples)
            spoken_text = sum(map(len, session.texts))
            player.add(samples)

        samples = microphone(time_heard, now)
        time_heard = now
        # Finding out what was said takes a moment, so don't hold up the session meanwhile.
        action = await asyncio.to_thread(stopper.hear, samples, player.is_talking())
        player.advance(time.perf_counter() - start)
        if action == "pause":
            player.paused = True
        elif action == "resume":
            player.paused = False
        elif action == "stop":
            player.drop()
            waiting_for_new_reply = True
            stopped_at = len(session.sent)  # the first second the model hasn't been given yet


async def _until_decided(session: Session, second: int, receiver: asyncio.Task, timeout: float = 30) -> None:
    deadline = time.perf_counter() + timeout
    while session.decided[second] is None and not receiver.done():
        if time.perf_counter() > deadline:
            raise EngineStuck(f"no answer for second {second} after {timeout} s")
        await asyncio.sleep(0.002)


async def _receive(ws, session: Session, start: float) -> None:
    async for raw in ws:
        now = time.perf_counter() - start
        event = json.loads(raw)
        if event["type"] == "session.closed":
            raise EngineStuck(f"session closed early: {event.get('reason')}")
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
    """When a listener hears each piece: once it has arrived and the previous one is done.

    This is for sessions without a `stopper`.
    """
    times, end = [], 0.0
    for sound in session.sounds:
        begin = max(sound.arrived, end)
        end = begin + len(sound.samples) / OUTPUT_RATE
        times.append((begin, end))
    return times


def listener_track(session: Session, length: float = 0.0) -> np.ndarray:
    """The model's speech as a listener hears it, including the waits."""
    if session.player is not None:
        track = session.player.track
        return np.pad(track, (0, max(0, int(length * OUTPUT_RATE) - len(track))))
    times = playback(session)
    end = max([length] + [e for _, e in times])
    track = np.zeros(int(end * OUTPUT_RATE) + 1, dtype=np.float32)
    for (begin, _), sound in zip(times, session.sounds):
        offset = int(begin * OUTPUT_RATE)
        room = len(track) - offset
        track[offset : offset + len(sound.samples)] = sound.samples[:room]
    return track
