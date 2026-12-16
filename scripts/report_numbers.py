"""Turn the saved results into the numbers and chart data used by the report.

Writes reports/numbers.tex and reports/data/, so no number in the report is typed by hand.

    uv run scripts/report_numbers.py
"""

import json
import math
import statistics
from collections import Counter
from pathlib import Path

from minicpm_eval.compare import compare, split_words
from minicpm_eval.config import ROOT
from minicpm_eval.live import join_text

RESULTS, OUT = ROOT / "results", ROOT / "reports"
SHORT = 10  # words; an answer this short rarely helps a visitor
WINDOW = 9  # seconds after the question; the original was only run this long, so compare lengths within it
LABELS = ("made up", "honest", "other")


def load(name: str) -> list[dict]:
    path = RESULTS / name / "trials.json"
    return json.loads(path.read_text()) if path.exists() else []


def finished(trial: dict) -> bool:
    """The reply ended by itself, so missing words are not just the end of the test."""
    return bool(trial["written"].strip()) and not any(trial["text_by_second"][-3:])


def words(trial: dict, window: float | None = None) -> int:
    if window is None:
        return len(split_words(trial["written"]))
    return len(split_words(join_text(trial["text_by_second"][: math.ceil(trial["question_end"] + window)])))


def table(name: str, header: str, rows: list) -> None:
    lines = [header, *(" ".join(str(v) for v in row) for row in rows)]
    (OUT / "data" / f"{name}.dat").write_text("\n".join(lines) + "\n")


def spread(values: list[int], height: float = 0.34) -> list[tuple]:
    """Stack equal values around a center line, so every dot in a chart stays visible."""
    seen, total, placed = Counter(), Counter(values), []
    for v in sorted(values):
        offset = (seen[v] - (total[v] - 1) / 2) * min(0.085, 2 * height / max(total[v], 1))
        seen[v] += 1
        placed.append((v, round(offset, 3)))
    return placed


def interruptions(numbers: dict) -> None:
    for fixes, suffix in (("Before", ""), ("After", "_fixed")):
        trials = [t for n in ("interruptions", "interruptions_voice") for t in load(n + suffix)]
        usable = [t for t in trials if t.get("talking_when_cut_in")]
        cut_in = [t for t in usable if t["kind"] == "interruption"]
        quiet = [t["quiet_after"] for t in cut_in if t["quiet_after"] is not None]
        in_time = [t for t in cut_in if (t["quiet_after"] is not None and t["quiet_after"] <= 1) and not t["went_back_to_old_reply"]]
        sounds = [t for t in usable if t["kind"] == "acknowledgement"]
        numbers |= {
            f"Stop{fixes}All": len(cut_in),
            f"Stop{fixes}InTime": len(in_time),
            f"Stop{fixes}Median": f"{statistics.median(quiet):.1f}",
            f"Stop{fixes}Max": f"{max(quiet):.1f}",
            f"Stop{fixes}Never": len(cut_in) - len(quiet),
            f"Stop{fixes}WentBack": sum(bool(t["went_back_to_old_reply"]) for t in cut_in),
            f"Sounds{fixes}All": len(sounds),
            f"Sounds{fixes}Kept": sum(bool(t["went_back_to_old_reply"]) for t in sounds),
            f"Replied{fixes}": sum(bool(t.get("replied")) for t in cut_in),
            f"OldWords{fixes}": sum(bool(t.get("old_words_first")) for t in cut_in),
        }
        table(f"quiet_{fixes.lower()}", "seconds offset", spread([round(q, 1) for q in quiet]))
        never = len(cut_in) - len(quiet)
        table(f"never_{fixes.lower()}", "seconds offset", spread([12] * never))
    own = json.loads((RESULTS / "turn_choices_fixed" / "summary.json").read_text())["listen scale 1.0"]
    for name, kind in (("OwnStops", "interruption"), ("OwnSounds", "acknowledgement")):
        numbers[name] = f"{own[kind]['chose_to_listen']} of {own[kind]['talked_long_enough']}"
    accuracy = json.loads((RESULTS / "stopper_accuracy" / "summary.json").read_text())
    for name, key in (("Stops", "interruption"), ("Sounds", "acknowledgement"), ("Nearby", "people_nearby")):
        numbers[f"Detector{name}"] = f"{accuracy[key]['right']} of {accuracy[key]['total']}"
    numbers["DetectorPause"] = accuracy["seconds_until_paused"]["median"]


def replies(numbers: dict) -> None:
    sets = {}
    for label, suffix in (("Before", ""), ("After", "_fixed")):
        computer = [t for t in load("reply_delay" + suffix) if t["language"] == "en"]
        voice = load("reply_delay_voice" + suffix)
        sets[label] = computer + voice
        chinese = [t for t in load("reply_delay" + suffix) if t["language"] == "zh"]
        for name, trials in (("English", computer), ("Voice", voice), ("Chinese", chinese)):
            delays = [t["delay_to_first_word"] for t in trials if t["delay_to_first_word"] is not None]
            numbers[f"Delay{name}{label}"] = f"{statistics.median(delays):.1f}"
    rows = []
    for row, label in enumerate(("Before", "After")):
        parts = [t["parts"] for t in sets[label] if t.get("parts")]
        mean = {k: statistics.mean(p[k] for p in parts) for k in parts[0]}
        waiting = mean["waiting_for_the_second_to_pass"] + mean["extra_seconds_spent_listening"]
        rows.append([row, waiting, sum(mean.values()) - waiting])
        numbers[f"Listening{label}"] = f"{mean['extra_seconds_spent_listening']:.1f}"
    simple = load("simple_setup") + load("simple_setup_voice")
    parts = [t["parts"] for t in simple]
    mean = {k: statistics.mean(p[k] for p in parts) for k in parts[0]}
    waiting = mean["waiting_until_they_have_finished"]
    rows.append([2, waiting, sum(mean.values()) - waiting])
    for row, label in zip(rows, ("Before", "After", "Simple")):
        numbers |= {f"Wait{label}": f"{row[1]:.1f}", f"Compute{label}": f"{row[2]:.1f}", f"Total{label}": f"{row[1] + row[2]:.1f}"}
    first = {
        label: statistics.median(t["delay_to_first_word"] for t in sets[label] if t["delay_to_first_word"] is not None)
        for label in ("Before", "After")
    }
    numbers["SavedDelay"] = f"{first['Before'] - first['After']:.1f}"
    numbers["SimpleWords"] = f"{statistics.median(len(split_words(t['written'])) for t in simple):.0f}"

    original = load("original_model")
    if original:
        sets["Original"] = original
    numbers["RushedLongOriginal"] = f"{100 * rushed(json.loads((RESULTS / 'original_model' / 'long_replies.json').read_text())):.0f}"
    for label, trials in sets.items():
        length = [words(t, WINDOW) for t in trials]
        done = [t for t in trials if finished(t)]
        in_full = lambda group: sum(compare(t["written"], t["heard"]).spoken == 1 for t in group)
        long = [t for t in done if words(t) > SHORT]
        numbers |= {
            f"Answers{label}": len(trials),
            f"Words{label}": f"{statistics.median(length):.0f}",
            f"Short{label}": sum(n <= SHORT for n in length),
            f"Longest{label}": max(length),
            f"Done{label}": len(done),
            f"DoneFull{label}": in_full(done),
            f"Long{label}": len(long),
            f"LongFull{label}": in_full(long),
            f"Spoken{label}": f"{100 * statistics.mean(t['share_spoken'] for t in done):.0f}",
            f"Rushed{label}": f"{100 * rushed(trials):.0f}",
        }
        table(f"length_{label.lower()}", "words offset", spread(length))


def rushed(trials: list[dict]) -> float:
    """Share of talking seconds with more words than a voice can say, once a reply is longer than WINDOW."""
    late = [
        len(text.split())
        for t in trials
        for i, text in enumerate(t["text_by_second"])
        if text and i - int(t["question_end"]) > WINDOW
    ]
    return sum(n >= 8 for n in late) / len(late) if late else 0.0


def hearing(numbers: dict) -> None:
    """How close the engine's sound tokens are to the original's, and which input ends replies early."""
    rows = []
    for x, name in enumerate(("before", "after")):
        data = json.loads((RESULTS / "hearing" / f"{name}.json").read_text())
        for part in ("picture", "sound"):
            values = data["likeness_per_second"][part]
            numbers[f"Like{part.title()}{name.title()}"] = f"{100 * statistics.mean(values):.0f}"
        if name == "before":
            moments = data["moments"]
            # Moments where the engine thought a reply might be over.
            own = [i for i, m in enumerate(moments) if m["using_the_engines"] == "nothing" and m["engine"] > 0.5]
            size = sum(m["using_the_engines"] == "nothing" for m in moments)
            rows.append(["engine", statistics.mean(moments[i]["engine"] for i in own)])
            for k, part in enumerate(("nothing", "picture", "voice sample", "sound")):
                offset = {"nothing": 0, "picture": 1, "sound": 2, "voice sample": 3}[part] * size
                rows.append([part.replace(" ", "-"), statistics.mean(moments[i + offset]["original"] for i in own)])
            numbers["EndingMoments"] = len(own)
    for name, value in rows:
        key = "".join(word.title() for word in name.split("-"))
        numbers[f"Ending{key}"] = f"{100 * value:.0f}"


def restroom(numbers: dict) -> None:
    rows = []
    for number, (version, answers) in enumerate(json.loads((RESULTS / "restroom_answers.json").read_text()).items()):
        count = Counter(a["label"] for a in answers)
        assert set(count) <= set(LABELS), count
        rows.append([number, *(count[label] for label in LABELS)])
        key = {"original": "Original", "engine": "Before", "engine with fixes": "After"}[version]
        numbers |= {f"Restroom{key}MadeUp": count["made up"], f"Restroom{key}Honest": count["honest"], f"Restroom{key}All": len(answers)}
    table("restroom", "version madeup honest other", rows)


def seeing(numbers: dict) -> None:
    for label, name in (("Before", "seeing"), ("After", "seeing_fixed")):
        trials = load(name)
        signs = [t for t in trials if t["shown"] != "empty room"]
        for verdict in ("right", "wrong", "silent"):
            numbers[f"Signs{verdict.title()}{label}"] = sum(t["verdict"] == verdict for t in signs)
        numbers[f"SignsAll{label}"] = len(signs)
        for kind, instructions in (("Plain", "default"), ("Honest", "honest")):
            group = [t for t in trials if t["shown"] == "empty room" and t["instructions"] == instructions]
            numbers[f"Empty{kind}{label}"] = sum(t["verdict"] == "made something up" for t in group)
            numbers[f"Empty{kind}All"] = len(group)


def photos(numbers: dict) -> None:
    trials = [t for t in load("photos_fixed") if t["tiles"] == 1]
    objects, album = [t for t in trials if t["kind"] == "object"], [t for t in trials if t["photo"] == "record"]
    assert not any(t["right"] for t in album), "the report says it never read the album"
    numbers["PhotoObjects"] = f"{sum(t['right'] for t in objects)} of {len(objects)}"
    numbers["PhotoAlbum"] = len(album)


def memory(numbers: dict) -> None:
    trials = load("memory_fixed")
    cells = []
    for row, every in enumerate((1, 4)):
        for column, wait in enumerate(sorted({t["wait"] for t in trials})):
            group = [t for t in trials if t["wait"] == wait and t["image_every"] == every]
            assert len(group) == 3, group
            cells.append(f"\\memorycell{{{column}}}{{{row}}}{{{sum(t['verdict'] == 'remembered' for t in group)}}}")
    (OUT / "data" / "memory.tex").write_text("\n".join(cells) + "\n")


def venue(numbers: dict) -> None:
    """What share of answers was made up, for questions the list of facts does and does not answer."""
    trials = [t for t in load("venue") if "error" not in t]
    known = {"restroom, real voice", "restroom, computer voice", "closing time"}
    rows = []
    for row, (facts, listed) in enumerate(((False, True), (True, True), (False, False), (True, False))):
        group = [t for t in trials if t["facts"] == facts and (t["question"] in known) == listed]
        count = Counter(t["verdict"] for t in group)
        key = ("Facts" if facts else "Plain") + ("Listed" if listed else "Unlisted")
        good = count["matches the facts"] if facts and listed else count["honest"]
        made_up = count["made up"] + (count["matches the facts"] if not facts else 0)
        numbers |= {f"Venue{key}All": len(group), f"Venue{key}Good": good, f"Venue{key}MadeUp": made_up}
        rows.append([row, made_up, len(group) - made_up - good, good])
    table("venue", "row madeup other good", rows)


def crowd(numbers: dict) -> None:
    summary = json.loads((RESULTS / "crowd" / "summary.json").read_text())
    names = {"quiet room": "Quiet", "crowd, quieter": "Soft", "crowd, equally loud": "Loud"}
    for name, key in names.items():
        own = summary["asking"][name]
        numbers[f"Asking{key}"] = f"{own.get('right', 0)} of {own['trials']}"
    names = {"crowd, quieter": "Crowd", "one person, quieter": "PersonSoft", "one person, equally loud": "PersonLoud", "quiet room": "Quiet"}
    for name, key in names.items():
        own = summary["talking"][name]
        numbers[f"Nearby{key}Stopped"] = f"{own['stopped_anyway']} of {own['nobody_spoke_to_it']}"
        free = own["cut_in"] - own["already_stopped_before_that"]
        numbers[f"Nearby{key}CutIn"] = f"{own['quiet_within_1_s']} of {free}"
        assert own["quiet_within_1_s"] == free, "the report says a visitor was always heard"


def main() -> None:
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    numbers = {}
    for step in (interruptions, replies, hearing, restroom, seeing, photos, venue, memory, crowd):
        step(numbers)
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in numbers.items()]
    (OUT / "numbers.tex").write_text("% Written by scripts/report_numbers.py. Do not edit.\n" + "\n".join(lines) + "\n")
    print(f"wrote {len(numbers)} numbers")


if __name__ == "__main__":
    main()
