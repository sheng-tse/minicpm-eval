"""Make sure nothing else is using the Mac while we measure time.

Part of the model's speech is computed on the CPU, so another busy program can
make replies look several times slower than they are.
"""

import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .engine import Engine

MAX_CPU = 12  # percent of the whole machine
MAX_GPU = 20
OURS = {"llama-omni-server", "python3", "python3.12", "ps", "top", "ffmpeg", "caffeinate"}
SLOW_SOUND = 900  # milliseconds for about one second of speech; on a quiet machine it takes about 320


@dataclass
class Load:
    cpu: float
    gpu: float

    @property
    def quiet(self) -> bool:
        return self.cpu <= MAX_CPU and self.gpu <= MAX_GPU


def current_load() -> Load:
    """Measure CPU and GPU use over about one second. Call it while the engine is idle."""
    top = _output("top", "-l", "2", "-n", "0", "-s", "1")
    idle = float(re.findall(r"([\d.]+)% idle", top)[-1])
    gpu = re.findall(r'"Device Utilization %"=(\d+)', _output("ioreg", "-r", "-d", "1", "-c", "IOAccelerator"))
    return Load(cpu=round(100 - idle, 1), gpu=max(map(float, gpu), default=0.0))


def wait_until_quiet(measure: Callable[[], Load] = current_load, pause: float = 10) -> Load:
    """Return once the machine is quiet, saying what is busy while waiting."""
    load = measure()
    told = False
    while not load.quiet:
        if not told:
            print(f"waiting: CPU {load.cpu:.0f}%, GPU {load.gpu:.0f}% in use by other programs ({_busiest()})", flush=True)
            told = True
        time.sleep(pause)
        load = measure()
    return load


def settled_load(measure: Callable[[], Load] = current_load, patience: int = 20) -> Load:
    """Measure the load once the engine has finished its own work.

    After a session ends, the engine can still be busy with speech it had queued.
    That isn't another program, so give it up to `patience` tries to go quiet.
    """
    load = measure()
    for _ in range(patience - 1):
        if load.quiet:
            break
        time.sleep(1)
        load = measure()
    return load


class Watcher(threading.Thread):
    """Notes which other programs are busy while a trial runs, so a slowdown can be explained."""

    def __init__(self, every: float = 5) -> None:
        super().__init__(daemon=True)
        self.every, self.seen, self._done = every, {}, threading.Event()

    def run(self) -> None:
        while not self._done.wait(self.every):
            for line in _output("ps", "-Aro", "%cpu=,comm=").splitlines()[:8]:
                use, name = line.split(None, 1)
                name = name.split("/")[-1].strip()
                if float(use) >= 40 and name not in OURS:
                    self.seen[name] = max(self.seen.get(name, 0), round(float(use)))

    def stop(self) -> dict[str, int]:
        self._done.set()
        self.join()
        return self.seen


def run_undisturbed(
    trial: Callable[[], dict],
    attempts: int = 8,
    allow_busy: bool = False,
    engine: Engine | None = None,
    pause: float = 45,
) -> dict:
    """Run `trial` with the machine quiet before and after, retrying if something else started.

    Something can also start and finish in between. If `engine` is given, a moment
    when it made speech far more slowly than usual counts as a disturbance too.
    After a disturbance it waits `pause` seconds, because most of them pass.

    The result says whether it was `undisturbed`, so a disturbed one can be left
    out, and how many tries it took. With `allow_busy` it runs right away, which is
    only good for checking that everything works, not for timing.
    """
    if allow_busy:
        return trial() | {"undisturbed": None}
    for attempt in range(1, attempts + 1):
        before = wait_until_quiet()
        log_start = engine.log_size() if engine else 0
        watcher = Watcher()
        watcher.start()
        try:
            result = trial()
        finally:
            others = watcher.stop()
        after = settled_load()
        slow = [t for t in engine.sound_times(log_start) if t > SLOW_SOUND] if engine else []
        if (after.quiet and not slow) or attempt == attempts:
            break
        reason = f"speech slowed down to {max(slow):.0f} ms" if slow else f"CPU {after.cpu:.0f}%, GPU {after.gpu:.0f}%"
        print(f"disturbed at {time.strftime('%H:%M')} ({reason}; busy: {others or 'nothing above 40% CPU'}), repeating", flush=True)
        time.sleep(pause)
    return result | {
        "undisturbed": after.quiet and not slow,
        "slow_moments": len(slow),
        "tries": attempt,
        "load_before": asdict(before),
        "load_after": asdict(after),
    }


def _busiest() -> str:
    lines = _output("ps", "-Aro", "%cpu=,comm=").splitlines()[:3]
    return ", ".join(line.split("/")[-1].strip() for line in lines)


def _output(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout
