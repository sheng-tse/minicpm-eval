import json

import pytest

from minicpm_eval.live import EngineStuck
from minicpm_eval.results import run_trials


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
