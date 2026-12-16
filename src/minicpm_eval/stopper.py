"""Notice when someone talks over the avatar, and decide whether it should stop.

MiniCPM-o only takes in sound once per second and often carries on regardless.
This runs beside it and needs no training:

1. Someone has been talking for a moment: pause the avatar at once.
2. Find out what they said. A short "uh-huh" or "okay" means carry on.
3. Anything else means stop: drop the speech that is still waiting, and have the
   model listen until the person has finished.

People nearby talk too. The visitor is the closest one, so a voice that is clearly
quieter than the visitor was while asking is left alone.
"""

import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from silero_vad import load_silero_vad

from .audio import INPUT_RATE

FRAME = 512  # samples per check, 32 ms
VOICE = 0.5  # how sure the detector must be that it hears a voice
PAUSE_AFTER = 0.19  # seconds of voice before pausing
JUDGE_AFTER = 0.9  # seconds of talking before deciding, if they haven't finished
FINISHED_AFTER = 0.35  # seconds of quiet that mean they have finished
GIVE_UP_AFTER = 2.5  # seconds of talking without a recognizable word, such as a murmuring crowd
QUIETER = 6  # dB below the visitor that make a voice someone else's

CARRY_ON = re.compile(
    r"^(?:\W*\b(?:a+h+a+|uh+|huh|uh-?huh|mm+|hmm+|mhm+|mm-?hmm+|hm+|oh|ah+|okay|ok|k|yeah|yes|yep|yup|right|sure|"
    r"i see|got it|cool|nice|wow|great|good|really|alright|all right)\b\W*)*$",
    re.IGNORECASE,
)
CARRY_ON_CHINESE = re.compile(r"^[\s阿嗯啊哦噢喔唔呃哈对對是的好行知道了解原来來如此这這样樣，。、！？,.!?]*$")


# A single Chinese syllable such as 嗯 or 对 is heard as many different characters, so
# any lone character means carry on, except the few that ask for something.
ONE_CHARACTER = re.compile(r"^\W*[\u3400-\u9fff]\W*$")
STOP_CHARACTERS = set("停等别別喂不慢")


def means_carry_on(words: str) -> bool:
    """Whether the words only show that someone is listening."""
    if ONE_CHARACTER.match(words):
        return not STOP_CHARACTERS & set(words)
    return bool(CARRY_ON.match(words) or CARRY_ON_CHINESE.match(words))


def quick_stopper(config: dict, language: str | None = None) -> "Stopper":
    """A Stopper that uses the small Whisper model from the settings."""
    from .transcribe import transcribe_quickly

    model = config["transcriber"]["quick_model"]
    return Stopper(lambda samples: transcribe_quickly(samples, model, language))


@dataclass
class Stopper:
    """Feed it the microphone in order. It answers with "pause", "resume", "stop" or None."""

    transcribe: Callable[[np.ndarray], str]
    events: list[dict] = field(default_factory=list)
    person_talking: bool = False
    state: str = "idle"  # idle, judging or stopped
    must_tell_model: bool = False  # the speech was stopped, but the model hasn't been told yet

    def __post_init__(self) -> None:
        torch.set_num_threads(1)
        self._detector = load_silero_vad()
        self._rest = np.zeros(0, np.float32)
        self._recent: list[bool] = []
        self._spoken: list[np.ndarray] = []
        self._quiet = self._time = 0.0
        self._visitor: deque[float] = deque(maxlen=round(5 * INPUT_RATE / FRAME))  # how loud they were
        self._levels: deque[float] = deque(maxlen=round(0.3 * INPUT_RATE / FRAME))
        self._murmur: float | None = None  # how loud the voices are that turned out not to say anything

    def model_should_listen(self) -> bool:
        """Whether to make the model listen during the second being sent now.

        At least one second is needed after every stop. Someone who says "Stop" may
        have finished before the next second is sent, and the model would go on.
        """
        listen = self.must_tell_model or (self.state == "stopped" and self.person_talking)
        self.must_tell_model = False
        return listen

    def hear(self, samples: np.ndarray, avatar_talking: bool) -> str | None:
        """Take in the next piece of microphone sound."""
        self._rest = np.concatenate([self._rest, samples])
        action = None
        while len(self._rest) >= FRAME:
            frame, self._rest = self._rest[:FRAME], self._rest[FRAME:]
            action = self._step(frame, avatar_talking) or action
        return action

    def _step(self, frame: np.ndarray, avatar_talking: bool) -> str | None:
        with torch.no_grad():
            voice = float(self._detector(torch.from_numpy(frame), INPUT_RATE)) > VOICE
        length = FRAME / INPUT_RATE
        self._time += length
        self._quiet = 0.0 if voice else self._quiet + length
        self._recent = (self._recent + [voice])[-round(0.3 / length) :]
        level = float((frame**2).mean())
        self._levels.append(level if voice else 0.0)
        if voice and not avatar_talking:
            self._visitor.append(level)
        if self._quiet > 1.5:
            self._murmur = None
        # Keep a little sound from before the voice started, so no word is cut.
        self._spoken.append(frame)
        if self.state == "idle":
            self._spoken = self._spoken[-round(0.5 / length) :]

        self.person_talking = self._quiet < FINISHED_AFTER and any(self._recent)
        talking = sum(self._recent) * length >= PAUSE_AFTER
        if self.state == "idle" and avatar_talking and talking and self._is_close_by():
            self.state = "judging"
            self._started = self._paused = self._time
            self._loudest = 0.0
            return self._note("pause")
        if self.state == "judging":
            self._loudest = max(self._loudest, self._loudness())
            finished = self._quiet >= FINISHED_AFTER
            if finished or self._time - self._started >= JUDGE_AFTER:
                words = self.transcribe(np.concatenate(self._spoken))
                endless = self._time - self._paused >= GIVE_UP_AFTER
                if means_carry_on(words) and endless:
                    self._murmur = self._loudest
                elif means_carry_on(words) and not finished:
                    self._started = self._time  # "okay, ..." may go on, so listen a little longer
                    return None
                self.state = "idle" if means_carry_on(words) else "stopped"
                self.must_tell_model = self.state == "stopped"
                return self._note("resume" if self.state == "idle" else "stop", words)
        if self.state == "stopped" and self._quiet >= FINISHED_AFTER:
            self.state = "idle"
        return None

    def _loudness(self) -> float:
        """Average power of the voice in the last moment."""
        voiced = [level for level in self._levels if level]
        return sum(voiced) / len(voiced) if voiced else 0.0

    def _is_close_by(self) -> bool:
        """Whether this voice is loud enough to be the visitor's."""
        loudness, quieter = self._loudness(), 10 ** (-QUIETER / 10)
        if self._murmur is not None and loudness < 2 * self._murmur:  # 3 dB louder stands out
            return False
        return not self._visitor or loudness >= quieter * sum(self._visitor) / len(self._visitor)

    def _note(self, action: str, words: str = "") -> str:
        self.events.append({"time": round(self._time, 3), "action": action} | ({"words": words} if words else {}))
        return action
