from minicpm_eval import machine
from minicpm_eval.machine import Load, run_undisturbed, wait_until_quiet

QUIET, BUSY = Load(cpu=3, gpu=2), Load(cpu=40, gpu=2)


def test_waits_for_other_programs():
    loads = iter([BUSY, BUSY, QUIET])
    assert wait_until_quiet(lambda: next(loads), pause=0) == QUIET


def use_loads(monkeypatch, *loads):
    remaining = iter(loads)
    monkeypatch.setattr(machine, "current_load", lambda: next(remaining))
    monkeypatch.setattr(machine, "wait_until_quiet", lambda: QUIET)
    monkeypatch.setattr(machine.time, "sleep", lambda seconds: None)


def test_repeats_a_disturbed_trial(monkeypatch):
    use_loads(monkeypatch, BUSY, QUIET)
    runs = []
    result = run_undisturbed(lambda: runs.append(1) or {"delay": 2.0})
    assert len(runs) == 2
    assert result["undisturbed"] and result["delay"] == 2.0


def test_marks_a_trial_that_never_ran_undisturbed(monkeypatch):
    use_loads(monkeypatch, BUSY, BUSY)
    assert not run_undisturbed(lambda: {}, attempts=2)["undisturbed"]
