"""Decide from a few trial conversations whether a long run is worth starting.

Reads the results of small runs made with --sample and ends with code 3 if
anything looks wrong.

    uv run scripts/check_ready.py results/check/reply results/check/stop
"""

import json
import statistics
import sys
from pathlib import Path


def problems(trials: list[dict]) -> list[str]:
    found = []
    if any("error" in t for t in trials):
        found.append(f"{sum('error' in t for t in trials)} trials failed")
    trials = [t for t in trials if "error" not in t]
    if any(not any(t["text_by_second"]) for t in trials):
        found.append("the model said nothing in at least one conversation")
    disturbed = [t for t in trials if t.get("undisturbed") is False]
    if len(disturbed) > len(trials) / 3:
        found.append("another program kept slowing the engine down")
    trials = [t for t in trials if t not in disturbed]

    if trials and "question" in trials[0]:
        # A reply cut off by the end of the test says nothing about lost words.
        finished = [t["share_spoken"] for t in trials if t["written"] and not any(t["text_by_second"][-3:])]
        if len(finished) < 4:
            found.append(f"only {len(finished)} replies finished, too few to judge the words")
        elif statistics.mean(finished) < 0.93:
            found.append(f"only {statistics.mean(finished):.0%} of the words were spoken")
        delay = statistics.median(t["delay_to_first_word"] or 99 for t in trials)
        if delay > 3.5:
            found.append(f"replies took {delay:.1f} s to start")
    elif trials:
        usable = [t for t in trials if t.get("talking_when_cut_in")]
        if len(usable) < 0.6 * len(trials):
            found.append(f"only {len(usable)} of {len(trials)} conversations can be used")
        for t in usable:
            late = t["quiet_after"] is None or t["quiet_after"] > 1
            if t["kind"] == "interruption" and (late or t.get("went_back_to_old_reply")):
                found.append(f"it did not stop for \"{t['line']}\"")
            if t["kind"] == "acknowledgement" and any(e["action"] == "stop" for e in t.get("stopper_events", [])):
                found.append(f"it stopped for \"{t['line']}\"")
    return found


def main() -> None:
    failed = False
    for folder in map(Path, sys.argv[1:]):
        trials = json.loads((folder / "trials.json").read_text())
        found = problems(trials)
        failed |= bool(found)
        print(f"{folder.name}: {len(trials)} conversations, {'; '.join(found) if found else 'all good'}", flush=True)
    if failed:
        print("STOPPED: the first few conversations did not look right")
        sys.exit(3)


if __name__ == "__main__":
    main()
