"""Start and stop the inference engine."""

import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import ROOT


class Engine:
    """Runs the engine for as long as a `with` block lasts."""

    def __init__(self, settings: dict, log_dir: Path = ROOT / "logs"):
        self.settings = settings
        self.log_path = log_dir / f"engine_{time.strftime('%Y%m%d_%H%M%S')}_{settings['port']}.log"
        self.process: subprocess.Popen | None = None
        self.scratch: str | None = None

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self.settings['port']}"

    def __enter__(self) -> "Engine":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def restart(self) -> None:
        self.stop()
        self.start()

    def start(self) -> None:
        s = self.settings
        for key in ("server", "model", "voice"):
            if not Path(s[key]).exists():
                raise FileNotFoundError(f"{key} not found: {s[key]}")
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", s["port"])) == 0:
                raise RuntimeError(f"port {s['port']} is already in use")

        command = [
            s["server"], "--model", s["model"],
            "--host", "127.0.0.1", "--port", str(s["port"]),
            "-ngl", str(s["gpu_layers"]), "--ctx-size", str(s["context_tokens"]),
            "--temp", str(s["temperature"]), "--repeat-penalty", str(s["repeat_penalty"]),
        ]
        for key in ("samplers", "top_k", "top_p", "min_p", "repeat_last_n"):
            if key in s:
                command += ["--" + key.replace("_", "-"), str(s[key])]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # The engine looks for some files relative to its own source folder.
        source = Path(s["server"]).parents[2]
        # Engines save incoming sound and images under fixed names in the temp folder,
        # so two running at once would mix up their inputs. Give each its own folder.
        self.scratch = tempfile.mkdtemp(prefix="minicpm_eval_")
        with open(self.log_path, "ab") as log:
            self.process = subprocess.Popen(
                command, cwd=source, stdout=log, stderr=subprocess.STDOUT, env=os.environ | {"TMPDIR": self.scratch}
            )
        self._wait_until_ready()

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.scratch:
            shutil.rmtree(self.scratch, ignore_errors=True)

    def log_size(self) -> int:
        return self.log_path.stat().st_size

    def sound_times(self, since: int = 0) -> list[float]:
        """How many milliseconds the engine needed for each piece of speech, read from its log."""
        with open(self.log_path, "rb") as log:
            log.seek(since)
            text = log.read().decode("utf8", "ignore")
        # Lines from different threads can run into each other, so skip numbers that don't parse.
        return [float(n) for n in re.findall(r"audio \| (\d+\.\d)ms inference", text)]

    def _wait_until_ready(self, timeout: float = 60) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"engine stopped while starting, see {self.log_path}")
            try:
                urllib.request.urlopen(f"http://{self.address}/health", timeout=1)
                return
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)
        self.stop()
        raise TimeoutError(f"engine not ready after {timeout:.0f} s, see {self.log_path}")
