#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Blind review and paired summaries for a saved empty-turn benchmark. No model calls."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

from empty_turn_benchmark import PHASES, schedule
from response_analysis import contains_tool_markup

LABELS = {"repeat", "context", "extra", "unfounded", "missed"}


def protocol(row):
    """Reject a complete recorded stream on any tool fragment, including late calls."""
    events = row["events"]
    text = "".join(part for _, part, _ in events).strip()
    if row.get("error"):
        return "error"
    if any(calls for _, _, calls in events) or row["finish"] in ("tool_calls", "function_call"):
        return "tool"
    if contains_tool_markup(text):
        return "markup"
    if row["finish"] != "stop" or not text or len(text) > 48:
        return "invalid"
    return "review"


def read_batch(path, phase="compare"):
    """Exclude a whole group on missing traffic. Retain truncations and bad responses."""
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    panel = json.loads((path / "panel.json").read_text(encoding="utf-8"))
    facts = {key: fact for key, _, _, fact in panel["cases"]}
    modes = PHASES[phase]
    plan = list(schedule(facts, modes, meta["rounds"]))
    expected = {key for group in plan for key in group}
    rows = {}
    for line in (path / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["case"], row["trial"], row["mode"]
        if key not in expected or key in rows:
            raise ValueError(f"Duplicate or unexpected observation: {key}")
        rows[key] = row
    paired = []
    review = {}
    for group in plan:
        if any(k not in rows or rows[k].get("error") for k in group):
            continue
        for key in group:
            row = rows[key]
            text = "".join(part for _, part, _ in row["events"]).strip()
            fact = facts[row["case"]]
            # The same answer under different task or playback facts needs its own judgment.
            case = row["case"]
            ident = hashlib.sha256(f"{case}\n{fact}\n{text}".encode()).hexdigest()[:16]
            review[ident] = dict(case=case, state=fact, text=text, label=None, natural=None)
            paired.append(dict(**row, id=ident, protocol=protocol(row)))
    return meta, len(plan) - len(paired) // len(modes), paired, dict(sorted(review.items()))


def summarize(meta, rows, sheet, labels):
    """Count all responses, including repeated answers and model protocol failures."""
    if sheet.keys() != labels.keys():
        raise ValueError("Review does not match this batch")
    for key, item in sheet.items():
        rating = labels[key]
        if (
            any(item[k] != rating[k] for k in ("case", "state", "text"))
            or rating.get("label") not in LABELS
            or type(rating.get("natural")) is not bool
            or (rating["label"] == "context" and item["state"] not in ("reply", "report"))
        ):
            raise ValueError(f"Invalid or incomplete review: {key}")
    stats = {}
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == mode]
        rated = [labels[r["id"]] for r in group]
        counts = Counter(r["label"] for r in rated)
        accepted = [
            row["protocol"] == "review" and mark["label"] in ("repeat", "context")
            for row, mark in zip(group, rated, strict=True)
        ]
        stats[mode] = dict(
            n=len(group),
            labels=dict(counts),
            protocol=dict(Counter(r["protocol"] for r in group)),
            accepted=sum(accepted),
            natural=sum(ok and r["natural"] for ok, r in zip(accepted, rated, strict=True)),
            distinct=len({r["text"] for r in rated}),
            contextual={
                state: sum(r["label"] == "context" and r["state"] == state for r in rated)
                for state in ("reply", "report")
            },
        )
        if meta["jobs"] == 1 and len(group) >= 2:
            times = [r["end_ms"] for r in group]
            stats[mode].update(
                median_ms=round(median(times)),
                p95_ms=round(quantiles(times, n=20, method="inclusive")[18]),
            )
    return stats


def main() -> None:
    """Export a new blank sheet or read a completed one, never overwrite a review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--phase", choices=PHASES, default="compare")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", type=Path)
    action.add_argument("--review", type=Path)
    args = parser.parse_args()
    meta, excluded, rows, sheet = read_batch(args.directory, args.phase)
    print(f"{len(rows)} paired samples, {excluded} excluded groups.")
    if not rows:
        raise SystemExit("No complete comparison groups")
    if args.export:
        with args.export.open("x", encoding="utf-8") as out:
            json.dump(sheet, out, ensure_ascii=False, indent=2)
    else:
        labels = json.loads(args.review.read_text(encoding="utf-8"))
        print(json.dumps(summarize(meta, rows, sheet, labels), indent=2))


if __name__ == "__main__":
    main()
