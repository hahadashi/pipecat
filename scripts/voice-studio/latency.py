#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Summarize Voice Studio first-audio timings locally without reading any credentials."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

# Times in different clock domains must never be subtracted from one another.
INTERVALS = {
    "llm_ttft": ("llm_request_started", "llm_raw_first_text"),
    "llm_to_sentence": ("llm_request_started", "llm_first_sentence"),
    "llm_stream": ("llm_request_started", "llm_stream_end"),
    "task_query_reply": ("task_query_started", "task_query_stream_end"),
    "task_query_total": ("llm_request_started", "task_query_stream_end"),
    "raw_to_route": ("llm_raw_first_text", "llm_route_released"),
    "sentence_to_tts": ("llm_first_sentence", "tts_text_ready"),
    "input_to_text": ("llm_input", "llm_route_released"),
    "text_to_tts": ("llm_route_released", "tts_text_ready"),
    "ws_connect": ("tts_connect_started", "tts_connect_ready"),
    "connection_ack": ("tts_connect_ready", "tts_connection_ack"),
    "session_ack": ("tts_connection_ack", "tts_session_started"),
    "reuse_failure": ("tts_reuse_started", "tts_reuse_failed"),
    "tts_setup": ("tts_text_ready", "tts_first_text_sending"),
    "first_send": ("tts_first_text_sending", "tts_first_text_sent"),
    "send_to_pcm": ("tts_first_text_sending", "tts_first_pcm_received"),
    "input_to_pcm": ("llm_input", "tts_first_pcm_received"),
    "tts_to_pcm": ("tts_text_ready", "tts_first_pcm_received"),
    "startup_buffer": ("tts_first_pcm_received", "tts_audio_released"),
    "audio_queue": ("tts_audio_released", "tts_pipeline_audio"),
    "output": ("tts_pipeline_audio", "start"),
    "tts_to_start": ("tts_text_ready", "start"),
    "input_to_start": ("llm_input", "start"),
    "ready_to_release": ("ready", "result_released"),
    "worker_to_release": ("worker_exited", "result_released"),
    "release_to_text": ("result_released", "llm_route_released"),
    "release_to_tts": ("result_released", "tts_text_ready"),
    "release_to_start": ("result_released", "start"),
    "ready_to_start": ("ready", "start"),
    "worker_to_start": ("worker_exited", "start"),
}
LINE = re.compile(r"(?:^| - )(voice_latency|investigation_benchmark) (\{.*\})\s*$")
ENDINGS = {
    "awaiting_receipts": "waiting",
    "tts_error": "failed",
    "tts_no_audio": "silent",
    "llm_stream_interrupted": "interrupted",
    "tts_interrupted": "interrupted",
    "playout_interrupted": "interrupted",
    "result_deferred": "deferred",
    "result_no_audio": "silent",
    "result_dropped": "dropped",
    "result_interrupted": "interrupted",
}


def _sample(events, task):
    first = next(iter(events.values()))
    last = next(reversed(events.values()))
    mode = last["mode"]
    report = "task_id" in first
    times = {name: item["time_ns"] for name, item in events.items()}
    # A benchmark "ready" event carries only the task UUID. Reject the whole
    # join if a versioned worker event disagrees with this playback attempt.
    if task.get("worker_exited", {}).get("version", first.get("version")) == first.get("version"):
        times.update({key: item["time_ns"] for key, item in task.items()})
    start = events.get("result_delivered" if report else "playout_start")
    outcome = "incomplete"
    if start:
        times["start"] = start["time_ns"]
        outcome = "started"
    elif (
        "llm_raw_tool" in times
        and "llm_stream_end" in times
        and "tts_text_ready" not in times
        and "task_query_started" not in times
    ):
        outcome = "tool_only"
    else:
        outcome = next((v for k, v in ENDINGS.items() if k in times), outcome)
    connection = events.get("tts_session_started", {}).get("connection")
    metrics = {}
    if start:
        for key in ("speech_to_playout_ms", "before_llm_ms", "first_input_to_text_ms"):
            if key in start:
                metrics[key] = start[key]
    # A probe ends at the audio sink. Never synthesize a track acknowledgement.
    if start or ("probe_pcm" in times and "tts_pipeline_audio" in times):
        if not start:
            outcome = "probe"
        for key, (a, b) in INTERVALS.items():
            if key == "session_ack" and connection == "reused":
                a = "tts_reuse_started"
            if a in times and b in times and times[a] <= times[b]:
                metrics[key + "_ms"] = round((times[b] - times[a]) / 1e6, 3)
    route = events.get("llm_request_started", {}).get("route", "direct")
    return dict(
        group=f"{mode}/{route}",
        outcome=outcome,
        metrics=metrics,
        **({"connection": connection} if connection in ("fresh", "reused", "fallback") else {}),
        **{
            k: first[k] for k in ("call_id", "reply_id", "turn", "version", "attempt") if k in first
        },
    )


def read_samples(lines, *, call_id=None, since=None, until=None, legacy=False):
    """Join by reply, never by whichever line was printed most recently."""
    groups = defaultdict(dict)
    tasks = defaultdict(dict)
    for line in lines:
        if (since and line[:19] < since) or (until and line[:19] >= until):
            continue
        if "voice_latency " not in line and "investigation_benchmark " not in line:
            continue
        match = LINE.search(line)
        if not match:
            continue
        try:
            item = json.loads(match[2])
        except ValueError:
            continue
        event = item.get("event")
        if not isinstance(event, str) or not isinstance(item.get("time_ns"), int):
            continue
        if match[1] == "investigation_benchmark":
            task = item.get("task_id")
            if not isinstance(task, str):
                continue
            if event in ("ready", "worker_exited"):
                tasks[task].setdefault(event, item)
            if (
                legacy
                and event
                in ("released", "delivered", "interrupted", "deferred", "no_audio", "dropped")
                and "attempt" in item
                and "mode" in item
            ):
                groups[task, item["attempt"]].setdefault("result_" + event, item)
            continue
        if legacy or not all(isinstance(item.get(k), str) for k in ("mode", "call_id", "reply_id")):
            continue
        if call_id is None or item["call_id"] == call_id:
            groups[item["call_id"], item["reply_id"]].setdefault(event, item)
    samples = []
    for events in groups.values():
        first = next(iter(events.values()))
        task = tasks.get(first.get("task_id"), {})
        if legacy:
            first["version"] = task.get("worker_exited", {}).get("version")
        sample = _sample(events, task)
        if legacy:
            sample["group"] = first["mode"] + "/legacy"
        samples.append(sample)
    return samples


def summarize(samples, *, by_connection=False):
    """Report each metric's own denominator and observed nearest-rank percentiles."""
    by_group = defaultdict(list)
    for sample in samples:
        group = sample["group"]
        if by_connection:
            group += "/" + sample.get("connection", "unknown")
        by_group[group].append(sample)
    report = {}
    for name, rows in by_group.items():
        series = defaultdict(list)
        for row in rows:
            for key, value in row["metrics"].items():
                series[key].append(value)
        stats = {}
        for key, values in series.items():
            values.sort()
            n = len(values)
            stats[key] = dict(
                n=n,
                mean=round(mean(values), 2),
                p50=values[math.ceil(n * 0.5) - 1],
                p95=values[math.ceil(n * 0.95) - 1],
            )
        report[name] = dict(counts=dict(Counter(r["outcome"] for r in rows)), metrics=stats)
    return report


def main():
    """Summarize local logs, optionally including one sanitized row per attempt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--since", help="Inclusive local log time, YYYY-MM-DD HH:MM:SS")
    parser.add_argument("--until", help="Exclusive local log time, YYYY-MM-DD HH:MM:SS")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--call-id")
    group.add_argument("--legacy-reports", action="store_true", help="Only pre-4.5 report events")
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--by-connection", action="store_true", help="Split fresh, reused and fallback sessions"
    )
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as lines:
        samples = read_samples(
            lines,
            call_id=args.call_id,
            since=args.since,
            until=args.until,
            legacy=args.legacy_reports,
        )
    if not samples:
        parser.error("No matching timings. For historical investigation logs use --legacy-reports.")
    result = {"groups": summarize(samples, by_connection=args.by_connection)}
    if args.details:
        result["samples"] = samples
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
