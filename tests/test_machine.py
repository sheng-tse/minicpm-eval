import pytest

from minicpm_eval import machine
from minicpm_eval.machine import Load, run_undisturbed, settled_load, wait_until_quiet

QUIET, BUSY = Load(cpu=3, gpu=2), Load(cpu=40, gpu=2)


def test_waits_for_other_programs():
    loads = iter([BUSY, BUSY, QUIET])
    assert wait_until_quiet(lambda: next(loads), pause=0) == QUIET


def use_loads(monkeypatch, *loads):
    remaining = iter(loads)
    monkeypatch.setattr(machine, "settled_load", lambda: next(remaining))
    monkeypatch.setattr(machine, "wait_until_quiet", lambda: QUIET)
    monkeypatch.setattr(machine.time, "sleep", lambda seconds: None)


def test_repeats_a_disturbed_trial(monkeypatch):
    use_loads(monkeypatch, BUSY, QUIET)
    runs = []
    result = run_undisturbed(lambda: runs.append(1) or {"delay": 2.0})
    assert len(runs) == result["tries"] == 2
    assert result["undisturbed"] and result["delay"] == 2.0


def test_marks_a_trial_that_never_ran_undisturbed(monkeypatch):
    use_loads(monkeypatch, BUSY, BUSY)
    assert not run_undisturbed(lambda: {}, attempts=2)["undisturbed"]


def test_the_engine_finishing_its_own_speech_is_not_a_disturbance(monkeypatch):
    monkeypatch.setattr(machine.time, "sleep", lambda seconds: None)
    engine_tail = Load(cpu=6, gpu=93)
    loads = iter([engine_tail, engine_tail, QUIET])
    assert settled_load(lambda: next(loads)) == QUIET
    assert settled_load(lambda: engine_tail, patience=3) == engine_tail


class FakeEngine:
    def __init__(self, *times):
        self.times = iter(times)

    def log_size(self):
        return 0

    def sound_times(self, since):
        return next(self.times)


def test_a_slow_moment_in_the_middle_counts_as_a_disturbance(monkeypatch):
    use_loads(monkeypatch, QUIET, QUIET)
    result = run_undisturbed(lambda: {}, engine=FakeEngine([320, 1800, 330], [320, 310]))
    assert result["tries"] == 2 and result["undisturbed"] and result["slow_moments"] == 0


def test_the_watcher_names_other_busy_programs(monkeypatch):
    listing = " 250.0 /Applications/Docker.app/com.docker.backend\n 180.0 /x/llama-omni-server\n  12.0 /usr/bin/small\n"
    monkeypatch.setattr(machine, "_output", lambda *command: listing)
    watcher = machine.Watcher(every=0.01)
    watcher.start()
    while not watcher.seen:
        pass
    assert watcher.stop() == {"com.docker.backend": 250}


def test_the_watcher_stops_even_if_the_trial_fails(monkeypatch):
    use_loads(monkeypatch, QUIET)
    running = machine.threading.active_count()

    def trial():
        raise ValueError("broken")

    with pytest.raises(ValueError):
        run_undisturbed(trial)
    assert machine.threading.active_count() == running
