import json

import pytest

from minicpm_eval.live import EngineStuck
from minicpm_eval.results import find_problem, run_trials, sample


class FakeEngine:
    restarts = 0

    def restart(self):
        self.restarts += 1


def test_restarts_a_stuck_engine_and_repeats_the_trial(tmp_path):
    engine, calls = FakeEngine(), []

    def run(number, plan):
        calls.append(number)
        if calls == [0, 1]:
            raise EngineStuck("refused")
        return {"answer": number}

    trials = run_trials([{"a": 1}, {"a": 2}], run, tmp_path, engine)
    assert [t["answer"] for t in trials] == [0, 1]
    assert engine.restarts == 1


def test_records_an_error_after_the_last_attempt(tmp_path):
    def run(number, plan):
        raise EngineStuck("refused")

    assert run_trials([{"a": 1}], run, tmp_path, FakeEngine())[0]["error"] == "EngineStuck: refused"


def test_an_unexpected_failure_does_not_end_the_run(tmp_path):
    def run(number, plan):
        if number == 0:
            raise ValueError("surprise")
        return {"answer": number}

    trials = run_trials([{"a": 1}, {"a": 2}], run, tmp_path, FakeEngine())
    assert trials[0]["error"] == "ValueError: surprise" and trials[1]["answer"] == 1


@pytest.mark.parametrize("finished, expected", [(False, [1]), (True, [0, 1])])
def test_continues_only_an_unfinished_run(tmp_path, finished, expected):
    (tmp_path / "trials.json").write_text(json.dumps([{"a": 1, "answer": "saved"}]))
    if finished:
        (tmp_path / "summary.json").write_text("{}")
    calls = []
    run_trials([{"a": 1}, {"a": 2}], lambda number, plan: calls.append(number) or {}, tmp_path, FakeEngine())
    assert calls == expected
    assert not (tmp_path / "summary.json").exists()


SPOKE, SILENT = {"text_by_second": ["", "Hi."]}, {"text_by_second": ["", ""]}


@pytest.mark.parametrize(
    "trials, problem",
    [
        ([SPOKE, SPOKE], None),
        ([SPOKE, SILENT], "said nothing"),
        ([SPOKE] * 5 + [SPOKE | {"undisturbed": False}] * 3, "disturbed"),
        ([SPOKE] * 5 + [{"error": "lost"}] * 3, "failed"),
    ],
)
def test_find_problem(trials, problem):
    found = find_problem(trials)
    assert (problem in found) if problem else found is None


def test_stops_when_most_trials_cannot_be_used(tmp_path):
    run = lambda number, plan: SPOKE | {"valid": number < 3}
    with pytest.raises(SystemExit) as stopped:
        run_trials([{"a": i} for i in range(20)], run, tmp_path, FakeEngine(), usable=lambda t: t["valid"])
    assert stopped.value.code == 3
    assert len(json.loads((tmp_path / "trials.json").read_text())) == 8


def test_a_silent_conversation_is_tried_again_before_stopping(tmp_path):
    engine, replies = FakeEngine(), iter([SILENT, SPOKE, SPOKE, SILENT, SILENT])
    with pytest.raises(SystemExit):
        run_trials([{"a": i} for i in range(5)], lambda number, plan: dict(next(replies)), tmp_path, engine)
    saved = json.loads((tmp_path / "trials.json").read_text())
    assert [any(t["text_by_second"]) for t in saved] == [True, True, False]
    assert saved[0]["first_try_was_silent"]
    assert engine.restarts == 0  # restarting would hide a fault that builds up over several conversations


def test_sample_reaches_different_lines_of_a_repeating_list():
    plans = [{"line": i % 6} for i in range(24)]
    picked = sample(plans, 8)
    assert len(picked) == 8 and len({p["line"] for p in picked}) >= 4
    assert picked == sample(plans, 8)
    assert sample(plans, None) == sample(plans, 100) == plans


def test_sample_can_include_every_line():
    plans = [{"line": i % 12} for i in range(48)]
    picked = sample(plans, 5, line=lambda p: p["line"])
    assert {p["line"] for p in picked} == set(range(12))
    assert len(sample(plans, 20, line=lambda p: p["line"])) == 20


def test_redo_repeats_only_disturbed_trials(tmp_path):
    saved = [{"a": 0, "undisturbed": True}, {"a": 1, "undisturbed": False}, {"a": 2, "undisturbed": True}]
    (tmp_path / "trials.json").write_text(json.dumps(saved))
    calls = []
    run = lambda number, plan: calls.append(number) or SPOKE | {"undisturbed": True}
    trials = run_trials([{"a": i} for i in range(3)], run, tmp_path, FakeEngine(), redo_disturbed=True)
    assert calls == [1]
    assert all(t["undisturbed"] for t in trials) and [t["a"] for t in trials] == [0, 1, 2]


def test_silence_can_be_a_result():
    silent = {"text_by_second": ["", ""], "may_be_silent": True}
    assert find_problem([SPOKE, silent]) is None
    assert find_problem([SPOKE, silent | {"may_be_silent": False}])
    assert find_problem([silent] * 8)
