"""The avatar's loudspeaker: plays speech in order, and can pause or drop it."""

import numpy as np

from .audio import OUTPUT_RATE

STEP = 0.01  # seconds
SAMPLES = round(OUTPUT_RATE * STEP)


class Player:
    """Plays queued speech as time moves on, and keeps what a listener heard in `track`."""

    def __init__(self) -> None:
        self.steps = 0  # how many steps have been played
        self.queue: list[np.ndarray] = []
        self.heard: list[np.ndarray] = []
        self.paused = False
        self.last_sound = -np.inf

    @property
    def time(self) -> float:
        return self.steps * STEP

    @property
    def track(self) -> np.ndarray:
        return np.concatenate(self.heard) if self.heard else np.zeros(0, np.float32)

    def add(self, samples: np.ndarray) -> None:
        self.queue.append(samples)

    def drop(self) -> None:
        """Throw away everything that hasn't been heard yet."""
        self.queue.clear()
        self.paused = False

    def is_talking(self, within: float = 0.6) -> bool:
        """Whether speech is waiting or was heard just now, so short pauses count as talking."""
        return bool(self.queue) or self.time - self.last_sound <= within

    def advance(self, to: float) -> None:
        """Play until time `to`."""
        while (self.steps + 1) * STEP <= to + 1e-9:
            out = np.zeros(SAMPLES, dtype=np.float32)
            filled = 0
            while self.queue and not self.paused and filled < SAMPLES:
                piece = self.queue[0]
                take = min(len(piece), SAMPLES - filled)
                out[filled : filled + take] = piece[:take]
                filled += take
                if take == len(piece):
                    self.queue.pop(0)
                else:
                    self.queue[0] = piece[take:]
            self.steps += 1
            if filled:
                self.last_sound = self.time
            self.heard.append(out)
