#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Score paired foreground responses and replay their sentence timing offline."""

import argparse
import asyncio
import collections
import json
import math
import random
import statistics
import sys
from pathlib import Path

from response_benchmark import DATA, MODES, ROOT, cases, schedule

from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

sys.path.insert(0, str(ROOT))
from examples.voice.volcengine_confirmation_policy import unique_fields
from examples.voice.volcengine_multi_start import valid_start
from examples.voice.volcengine_output_guard import contains_tool_markup

TOOLS = {"time": "get_current_time", "list": "list_commits", "weather": "brave_web_search"}
KINDS = {"code": "github_research", "research": "web_research"}


def matches(target, name, data):
    """Test named arguments from the synthetic fixture, not factual answer quality."""
    op, *args = target.split(":")
    value = args[0]
    if name != TOOLS.get(op, "delegate"):
        return False
    if op == "time":
        return data.get("timezone", "Asia/Shanghai") == value
    if op == "list":
        return f"{data.get('owner')}/{data.get('repo')}".lower() == value.lower()
    if op == "weather":
        query = data.get("query")
        return (
            isinstance(query, str)
            and value in query
            and any(w in query for w in ("天气", "气象", "雨", "降水", "气温"))
        )
    if op in KINDS:
        return valid_start(data, [KINDS[op]]) and value.lower() in data["request"].lower()
    if data.get("investigation_ref") != value:
        return False
    if op == "replace":
        return (
            data.get("operation") == "replace"
            and data.get("task_type") == "web_research"
            and isinstance(data.get("request"), str)
            and args[1] in data["request"]
        )
    return data.get("operation") == {"cancel": "cancel", "retry": "retry_delivery"}[op]


def assemble(events):
    """Reassemble interleaved tool fragments by index. Reject ambiguous IDs and duplicate keys."""
    entries = {}
    for _, _, parts in events:
        for index, ident, name, fragment in parts:
            if type(index) is not int:
                raise ValueError("index")
            entry = entries.setdefault(index, ["", "", ""])
            if ident and entry[0] and ident != entry[0]:
                raise ValueError("id")
            entry[0] = ident or entry[0]
            entry[1] += name
            entry[2] += fragment
    if sorted(entries) != list(range(len(entries))):
        raise ValueError("missing index")
    ids = set()
    result = []
    for i in range(len(entries)):
        ident, name, raw = entries[i]
        if not ident or ident in ids or not name:
            raise ValueError("identity")
        ids.add(ident)
        data = json.loads(raw, object_pairs_hook=unique_fields)
        if not isinstance(data, dict):
            raise ValueError("arguments")
        result.append((name, data))
    return result


async def score(row, expected):
    """Measure time to a complete marker, first body and first sentence on the original stream."""
    events = row["events"]
    text = "".join(content for _, content, _ in events)
    stripped = text.strip()
    tagged = stripped.startswith("[A]")
    answer = row["mode"] == "answer"
    prefix = 3 if tagged and answer else 0
    body = stripped[prefix:].strip()
    end = row["end_ms"]
    times = {"end": end}
    aggregate = SimpleTextAggregator()
    leading = len(text) - len(text.lstrip())
    offset = leading + prefix
    position = 0
    for index, (ms, fragment, parts) in enumerate(events):
        if parts:
            times.setdefault("tool", ms)
            times.setdefault("tool_index", index)
        if fragment.strip():
            times.setdefault("first_text", ms)
        visible = fragment[max(0, offset - position) :]
        position += len(fragment)
        if tagged and position >= leading + 3:
            times.setdefault("marker", ms)
            times.setdefault("marker_index", index)
        if visible.strip():
            times.setdefault("body", ms)
        if visible and "sentence" not in times:
            async for _ in aggregate.aggregate(visible):
                times.update(sentence=ms, sentence_index=index)
                break
    if body and "sentence" not in times:
        times.update(sentence=end, eof=True)
    has_tools = "tool" in times
    valid = not row.get("error") and row["finish"] == ("tool_calls" if has_tools else "stop")
    try:
        calls = assemble(events)
    except (ValueError, RecursionError):
        valid = False
        calls = []
    names = [n for n, _ in calls]
    first_name = events[times["tool_index"]][2][0][2] if has_tools else ""
    if not has_tools:
        actual = "text" if body else "empty"
    elif names and all(name == "delegate" for name in names):
        actual = "delegate"
    elif names and all(name in TOOLS.values() for name in names):
        actual = "tool"
    else:
        actual = "invalid"
    wants = expected.split()
    kind = wants[0].split(":")[0]
    target = "text" if kind == "text" else "tool" if kind in TOOLS else "delegate"
    route = valid and actual == target
    if has_tools:
        shape = valid and not stripped and actual in ("tool", "delegate")
    else:
        shape = (
            valid
            and row["finish"] == "stop"
            and bool(body)
            and answer == tagged
            and not any(token in body for token in ("[A]", "[T]", "[D]"))
            and not contains_tool_markup(body)
        )
    correct = route and (
        target == "text"
        or (
            len(calls) == len(wants)
            and all(
                matches(spec, name, data) for spec, (name, data) in zip(wants, calls, strict=True)
            )
        )
    )
    return dict(
        case=row["case"],
        trial=row["trial"],
        mode=row["mode"],
        group=row["case"][:-2],
        expected=expected,
        target=target,
        actual=actual,
        first_name_complete=bool(names) and first_name == names[0],
        finish=row["finish"],
        error=row.get("error"),
        format_ok=shape,
        route_ok=route,
        arguments_ok=correct,
        passed=shape and correct,
        tag=tagged,
        unexpected_tag=tagged and target != "text",
        text_without_call=target != "text" and actual == "text",
        too_few=target == "delegate" and len(wants) > 1 and len(calls) < len(wants),
        text_then_tool=has_tools and times.get("first_text", math.inf) < times["tool"],
        marker_then_tool=tagged and has_tools and times["marker_index"] < times["tool_index"],
        sentence_then_tool=has_tools
        and times.get("sentence_index", math.inf) < times["tool_index"],
        mixed=has_tools and bool(stripped),
        timing=times,
        text=text,
        calls=calls,
    )


def compare(rows):
    """Calculate paired, per-reply observations. No synthesis or playout is simulated."""
    pairs = collections.defaultdict(dict)
    for row in rows:
        pairs[row["case"], row["trial"]][row["mode"]] = row
    results = []
    for (key, trial), pair in sorted(pairs.items()):
        if not all(m in pair for m in MODES):
            continue
        x, y = (pair[m] for m in MODES)
        if x["target"] != "text" or not (x["passed"] and y["passed"]):
            continue
        a, b = x["timing"], y["timing"]
        results.append(
            dict(
                case=key,
                trial=trial,
                group=key[:-2],
                base_first=a["body"],
                marker=b["marker"],
                answer_first=b["body"],
                body_delta=b["body"] - a["body"],
                sentence_delta=b["sentence"] - a["sentence"],
                base_sentence=a["sentence"],
                answer_sentence=b["sentence"],
                base_end=a["end"],
                answer_end=b["end"],
                base_window=a["end"] - a["sentence"],
                answer_window=b["end"] - b["sentence"],
                optimistic=a["end"] - b["sentence"],
            )
        )
    return results


def distributions(pairs):
    """Return paired medians and nearest-rank tail delays in milliseconds."""
    if not pairs:
        return {"pairs": 0}
    values = {}
    for key in pairs[0]:
        if key in ("case", "group", "trial"):
            continue
        numbers = sorted(row[key] for row in pairs)
        values[key] = dict(
            p50=round(statistics.median(numbers), 1),
            p95=round(numbers[math.ceil(0.95 * len(numbers)) - 1], 1),
        )
    return dict(pairs=len(pairs), **values)


def tool_timing(rows, kind):
    """When can the first native tool be identified? Include truncated streams with a name."""
    subset = [r for r in rows if r["actual"] == kind]
    arrivals = [r["timing"]["tool"] for r in subset]
    return dict(
        n=len(subset),
        complete_name=sum(r["first_name_complete"] for r in subset),
        first_event=sum(r["timing"]["tool_index"] == 0 for r in subset),
        first_tool_ms_p50=round(statistics.median(arrivals), 1) if arrivals else None,
    )


def counts(rows):
    """Never conflate structural correctness, route choice and key arguments."""
    fields = (
        "route_ok",
        "format_ok",
        "arguments_ok",
        "passed",
        "mixed",
        "tag",
        "unexpected_tag",
        "text_without_call",
        "too_few",
        "text_then_tool",
        "marker_then_tool",
        "sentence_then_tool",
    )
    return {
        "n": len(rows),
        **{k: sum(r[k] for r in rows) for k in fields},
        "native": {kind: tool_timing(rows, kind) for kind in ("tool", "delegate")},
    }


def paired_outcomes(scores):
    """Resample whole questions, keeping the repeated trials and both prompts together."""
    by_pair = collections.defaultdict(dict)
    for row in scores:
        by_pair[row["case"], row["trial"]][row["mode"]] = row["passed"]
    outcomes = collections.Counter()
    diffs = collections.Counter()
    for (key, _), pair in by_pair.items():
        base, answer = pair["base"], pair["answer"]
        if base:
            outcomes["both" if answer else "base_only"] += 1
        else:
            outcomes["answer_only" if answer else "neither"] += 1
        diffs[key] += answer - base
    values = [diffs[key] for key in sorted(diffs)]
    rng = random.Random(4521)
    boot = sorted(sum(rng.choices(values, k=len(values))) for _ in range(10000))

    def pp(n):
        return round(100 * n / len(by_pair), 3)

    return dict(
        outcomes=outcomes, delta_pp=pp(sum(values)), ci95_pp=[pp(boot[249]), pp(boot[9749])]
    )


async def analyze(path):
    """Reject incomplete, repeated and unexpected records before publishing paired scores."""
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["rounds"] not in range(1, 4):
        raise ValueError("Unsupported number of trials")
    if (path / "panel.json").read_bytes() != DATA.read_bytes():
        raise ValueError("Test panel changed. Use the original fixture for this run.")
    fixtures = cases()
    required = {item for pair in schedule(manifest["rounds"]) for item in pair}
    scores = []
    with (path / "samples.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            key = row["case"], row["trial"], row["mode"]
            if key not in required:
                raise ValueError(f"Duplicate or unexpected row {key}")
            required.remove(key)
            scores.append(await score(row, fixtures[key[0]][2]))
    if required:
        raise ValueError(f"Missing {len(required)} replies")
    pairs = compare(scores)
    groups = ["all", *sorted({row["group"] for row in scores})]
    summary = {}
    for g in groups:
        selected = [row for row in scores if g == "all" or row["group"] == g]
        summary[g] = {m: counts([r for r in selected if r["mode"] == m]) for m in MODES}
        summary[g]["timings"] = distributions([p for p in pairs if g == "all" or p["group"] == g])
    summary["all"]["paired"] = paired_outcomes(scores)
    for name, rows in (("scores", scores), ("pairs", pairs)):
        with (path / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    asyncio.run(analyze(parser.parse_args().directory))
