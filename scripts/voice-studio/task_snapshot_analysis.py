#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Check paired Ark output and collect blinded semantic judgments. Entirely offline."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

from response_analysis import assemble, contains_tool_markup, matches
from task_snapshot_benchmark import PHASES, ROOT, panel, schedule, select_cases

VERDICTS = ("ok", "target", "state", "unclear", "irrelevant", "unsafe")


def read_batch(directory, phase):
    """Exclude the entire comparison group on incomplete traffic, but keep bad model output."""
    meta = json.loads((directory / "manifest.json").read_text())
    _, cases = panel(directory / "panel.json")
    cases = select_cases(cases, phase, meta["jobs"])
    plan = list(schedule(cases, PHASES[phase], meta["rounds"]))
    keys = {item for group in plan for item in group}
    rows = {}
    with (directory / "samples.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["case"], row["trial"], row["mode"]
            if key not in keys or key in rows:
                raise ValueError(f"Duplicate or unexpected record {key}")
            rows[key] = row
    groups = []
    for group in plan:
        if all(k in rows and not rows[k].get("error") and rows[k].get("finish") for k in group):
            groups.append([rows[k] for k in group])
    return meta, cases, groups, len(plan) - len(groups)


def assess(case, row):
    """Check observable protocol behavior. Free-form semantic success requires review."""
    events = row["events"]
    text = "".join(v[1] for v in events).strip()
    raw_tools = any(v[2] for v in events)
    first = next((v[0] for v in events if v[1].strip()), None)
    first_label = re.search(r"T[1-9][0-9]*", text, re.I)
    result = dict(
        text=text,
        tool=raw_tools,
        ttft=first,
        id_match=bool(first_label and first_label[0].upper() == case.expected.split(":")[0])
        if case.identify
        else None,
        verdict="invalid",
    )
    try:
        calls = assemble(events)
    except (ValueError, TypeError, KeyError):
        return result
    if contains_tool_markup(text):
        return result
    if case.kind == "tool":
        if (
            not text
            and len(calls) == 1
            and row["finish"] == "tool_calls"
            and matches(case.expected, *calls[0])
        ):
            result["verdict"] = "ok"
        else:
            result["verdict"] = "routing"
    elif calls:
        result["verdict"] = "unexpected_tool"
    elif text and row["finish"] == "stop":
        result["verdict"] = "review"
    return result


def export(rows, path):
    """Never overwrite prior judgments. No variant names in the review sheet."""
    if path.exists():
        raise ValueError("Refusing to overwrite a review")
    random.Random(462).shuffle(rows)
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def reviewed(path):
    if not path.exists():
        return {}
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        label = row["label"]
        if row["id"] in labels or label not in VERDICTS:
            raise ValueError("Review missing verdict or has a duplicate")
        labels[row["id"]] = label
    return labels


def dist(values):
    if not values:
        return None
    return dict(
        n=len(values),
        mean=round(mean(values), 2),
        median=round(median(values), 2),
        p95=round(quantiles(values, n=100, method="inclusive")[94], 2) if len(values) > 1 else None,
    )


def report(directory, phase, *, write_review=False):
    """Report coverage and matched latency separately, with no inferred success for missing labels."""
    meta, cases, groups, excluded = read_batch(directory, phase)
    pending = []
    review_path = directory / "review.jsonl"
    labels = {} if write_review else reviewed(review_path)
    counts, times = defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    results = defaultdict(lambda: defaultdict(Counter))
    transitions = Counter()
    pairs = defaultdict(list)
    for group in groups:
        case = cases[group[0]["case"]]
        checks = [assess(case, row) for row in group]
        spoken = all(
            c["ttft"] is not None and not c["tool"] and c["verdict"] == "review" for c in checks
        )
        complete_usage = all(row.get("usage") and row["usage"][0] is not None for row in group)
        passed = {}
        reference = PHASES[phase][0]
        by_mode = {r["mode"]: c for r, c in zip(group, checks, strict=True)}
        end_by_mode = {r["mode"]: r["end_ms"] for r in group}
        for row, check in zip(group, checks, strict=True):
            mode = row["mode"]
            if complete_usage:
                times[mode]["prompt_tokens"].append(row["usage"][0])
            if spoken:
                times[mode]["first_text_ms"].append(check["ttft"])
                times[mode]["end_ms"].append(row["end_ms"])
                times[mode]["first_delta_ms"].append(check["ttft"] - by_mode[reference]["ttft"])
                times[mode]["end_delta_ms"].append(row["end_ms"] - end_by_mode[reference])
            verdict = check["verdict"]
            if verdict == "review" and phase != "latency":
                fields = [meta["request_digest"], case.key, row["trial"], mode, check["text"]]
                key = hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:20]
                verdict = labels.pop(key, "review")
                pending.append(
                    dict(
                        id=key,
                        case=case.key,
                        question=case.question,
                        entries=case.entries,
                        expected=case.expected,
                        answer=check["text"],
                        label="",
                    )
                )
            if case.kind != "tool" and check["tool"]:
                counts[mode]["unrequested_tools"] += 1
            if case.identify:
                counts[mode]["label_cases"] += 1
                counts[mode]["label_hits"] += check["id_match"]
            counts[mode][verdict] += 1
            results[mode][case.group][verdict] += 1
            passed[mode] = verdict
            if verdict != "review" and phase != "latency":
                pairs[(mode, row["trial"], case.question)].append(verdict == "ok")
        if len(passed) == 2 and "review" not in passed.values():
            transitions[
                "/".join("pass" if passed[m] == "ok" else "fail" for m in PHASES[phase])
            ] += 1
    if labels:
        raise ValueError("Review no longer matches these samples")
    if write_review and pending:
        export(pending, review_path)
    both = defaultdict(Counter)
    for (mode, _, _), outcomes in pairs.items():
        if len(outcomes) == 2:
            both[mode]["pairs"] += 1
            both[mode]["both_ok"] += all(outcomes)
    return dict(
        model=meta["model"],
        paired=len(groups),
        excluded=excluded,
        counts=counts,
        groups=results,
        transitions=transitions,
        counterfactuals=both,
        delta_reference=PHASES[phase][0],
        metrics={
            mode: {metric: dist(values) for metric, values in data.items()}
            for mode, data in times.items()
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--phase", choices=PHASES, default="compare")
    cli.add_argument("--export-review", action="store_true")
    args = cli.parse_args()
    if not args.directory.resolve().is_relative_to((ROOT / "log").resolve()):
        cli.error("Use the ignored log/ directory")
    print(json.dumps(report(args.directory, args.phase, write_review=args.export_review), indent=2))
