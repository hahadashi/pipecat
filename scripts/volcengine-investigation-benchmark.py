#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Benchmark the running voice studio with fixed RTVI text and real backend calls."""

import argparse
import asyncio
import json
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import aiohttp
from aiortc import AudioStreamTrack, RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaBlackhole

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "29b8c7e7dd1b3c254ba05bf11963dd5e0b1d5fed"
SCENARIO = "github-voice-interruption"
PROMPT = (
    "请委派后台 Agent 调查 hahadashi/pipecat 最近一次改进语音打断的提交，"
    "说明它如何做到开口后清空剩余音频，并给出提交 SHA 和代码依据。"
    f"以 {PINNED_COMMIT} 为历史截止点，调查该提交及前面的提交，不要查询之后的改动。"
)


def summarize(events, expected_commit):
    def time_of(name):
        return next((entry["time_ns"] for entry in events if entry["event"] == name), None)

    def elapsed(start, end):
        if start is not None and end is not None:
            return round((end - start) / 1_000_000, 1)
        return None

    started = time_of("accepted")
    ready = time_of("ready")
    patch = next(
        (
            entry["time_ns"]
            for entry in events
            if entry["event"] == "patch_received" and expected_commit.startswith(entry["commit"])
        ),
        None,
    )
    calls = [entry for entry in events if entry["event"] == "tool_called"]
    unique_calls = {(entry["tool"], entry["key"]) for entry in calls}
    ready_event = next((entry for entry in events if entry["event"] == "ready"), {})
    delivered_event = next((entry for entry in events if entry["event"] == "delivered"), {})
    # Historical logs recorded delivery at release and had no track acknowledgement.
    released = time_of("released")
    first_frame = time_of("delivered") if released is not None else None
    cited_commits = ready_event.get("cited_patch_commits")
    reuse_enabled = time_of("tool_dedup_enabled") is not None
    budget = next((entry for entry in events if entry["event"] == "research_budget_configured"), {})
    summary = next((entry for entry in events if entry["event"] == "research_summary_started"), {})
    observed_summary = next(
        (entry for entry in events if entry["event"] == "research_summary_observed"), {}
    )
    decisions = Counter(
        entry["decision"] for entry in events if entry["event"] == "research_tool_decision"
    )
    return {
        "task_id": events[0]["task_id"] if events else None,
        "outcome": ready_event.get("outcome"),
        "delivery": next(
            (entry["event"] for entry in events if entry["event"] in {"delivered", "dropped"}), None
        ),
        "delivery_mode": delivered_event.get("mode"),
        "tool_calls": len(calls),
        "tool_calls_after_expected_patch": (
            sum(entry["time_ns"] > patch for entry in calls) if patch is not None else None
        ),
        "tool_calls_by_name": dict(Counter(entry["tool"] for entry in calls)),
        "repeated_calls": len(calls) - len(unique_calls),
        "mcp_calls": (
            sum(entry["event"] == "mcp_call_started" for entry in events) if reuse_enabled else None
        ),
        "mcp_calls_after_expected_patch": (
            sum(
                entry["event"] == "mcp_call_started" and entry["time_ns"] > patch
                for entry in events
            )
            if patch is not None and reuse_enabled
            else None
        ),
        "closeout_mode": budget.get("mode"),
        "max_mcp_calls": budget.get("max_mcp_calls"),
        "summary_reserve_secs": budget.get("summary_reserve_secs"),
        "budget_blocked_calls": decisions["block"],
        "budget_would_block_calls": decisions["would_block"],
        "budget_timed_out_calls": sum(
            entry["event"] == "research_tool_deadline" for entry in events
        ),
        "budget_summary_reason": summary.get("reason"),
        "budget_observed_summary_reason": observed_summary.get("reason"),
        "budget_summary_to_ready_ms": elapsed(summary.get("time_ns"), ready),
        "tool_reuses": (
            sum(entry["event"] == "tool_reused" for entry in events) if reuse_enabled else None
        ),
        "cancelled_tools": sum(entry["event"] == "tool_cancelled" for entry in events),
        "first_expected_patch_ms": elapsed(started, patch),
        "expected_patch_cited": (
            any(expected_commit.startswith(commit) for commit in cited_commits)
            if cited_commits is not None
            else None
        ),
        "first_candidate_output_ms": elapsed(started, time_of("candidate_output")),
        "first_report_sentence_ms": elapsed(started, time_of("first_report_sentence_ready")),
        "result_ready_ms": elapsed(started, ready),
        "expected_patch_to_ready_ms": elapsed(patch, ready),
        "ready_to_delivery_ms": elapsed(
            ready, released if released is not None else time_of("delivered")
        ),
        "ready_to_first_frame_ms": elapsed(ready, first_frame),
        "release_to_first_frame_ms": elapsed(released, first_frame),
        "deferred_count": sum(entry["event"] == "deferred" for entry in events),
        "was_held": time_of("held") is not None,
    }


def playout_summary(log_path, offset):
    """Measure confirmation and report playout in the dedicated server log."""
    confirmation_end = report_start = report_end = None
    synthesis_completed = None
    report_pending = track_events = False
    gaps = []
    with log_path.open("rb") as log:
        log.seek(offset)
        for raw_line in log:
            line = raw_line.decode(errors="replace")
            if "event=accepted operation=" in line:
                confirmation_end = None
            elif "event=result_released " in line:
                report_pending = track_events = True
                synthesis_completed = None
            elif "event=result_deferred " in line or "event=result_dropped" in line:
                report_pending = False
                synthesis_completed = None
            elif track_events and "event=result_delivered " in line:
                report_start = datetime.fromisoformat(line[:23])
            elif track_events and "event=result_playout_ended " in line:
                report_end = datetime.fromisoformat(line[:23])
                break
            elif track_events and "event=result_interrupted " in line:
                break
            elif not track_events and "event=report_text_to_tts " in line:
                report_pending = True
            elif (
                not track_events
                and "voice_timing " in line
                and report_pending
                and "event=playout_start " in line
            ):
                report_start = datetime.fromisoformat(line[:23])
            elif not track_events and "voice_timing " in line and "event=playout_stop " in line:
                if report_start is not None:
                    report_end = datetime.fromisoformat(line[:23])
                    break
                confirmation_end = datetime.fromisoformat(line[:23])
            elif report_pending and "event=synthesis_end " in line:
                synthesis_completed = "completed=True" in line
            elif report_start is not None and (
                gap := re.search(r"event=tts_playout_underrun gap_ms=(\d+)", line)
            ):
                gaps.append(int(gap[1]))
    return {
        "confirmation_to_report_ms": (
            round((report_start - confirmation_end).total_seconds() * 1000)
            if confirmation_end is not None and report_start is not None
            else None
        ),
        "report_playout_ms": (
            round((report_end - report_start).total_seconds() * 1000)
            if report_end is not None
            else None
        ),
        "report_queue_gaps": len(gaps) if report_start is not None else None,
        "report_queue_gap_ms": sum(gaps) if report_start is not None else None,
        "report_synthesis_completed": synthesis_completed,
    }


async def follow_run(log_path, events):
    task_id = None
    with log_path.open("rb") as log:
        log.seek(0, 2)
        while True:
            position = log.tell()
            line = log.readline()
            if not line.endswith(b"\n"):
                log.seek(position)
                await asyncio.sleep(0.1)
                continue
            _, marker, payload = line.partition(b" - investigation_benchmark ")
            if not marker:
                continue
            entry = json.loads(payload)
            if entry["event"] == "accepted":
                if task_id is not None:
                    raise RuntimeError("Benchmark requires a dedicated idle studio server.")
                task_id = entry["task_id"]
            if entry["task_id"] == task_id:
                events.append(entry)
                if entry["event"] == "dropped":
                    return
                if {"ready", "delivered"} <= {event["event"] for event in events}:
                    return


async def run_once(offer_url, log_path, events):
    peer = RTCPeerConnection()
    peer.addTrack(AudioStreamTrack())
    sink = MediaBlackhole()
    channel = peer.createDataChannel("data")
    ready = asyncio.Event()
    prepared_report_played = asyncio.Event()
    prepared_report_seen = False

    def send(message_type, data):
        channel.send(
            json.dumps({"label": "rtvi-ai", "type": message_type, "id": uuid4().hex, "data": data})
        )

    @channel.on("open")
    def on_open():
        send("client-ready", {"version": "2.3.0", "about": {"library": SCENARIO}})

    @channel.on("message")
    def on_message(message):
        nonlocal prepared_report_seen
        try:
            event = json.loads(message)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        event_type = event.get("type")
        if event_type == "bot-ready":
            ready.set()
        elif event_type == "bot-output":
            data = event.get("data") or {}
            if data.get("output_type") == "investigation-report" and data.get("text"):
                prepared_report_seen = True
        elif event_type == "bot-stopped-speaking" and prepared_report_seen:
            prepared_report_played.set()

    @peer.on("track")
    async def on_track(track):
        sink.addTrack(track)
        await sink.start()

    watcher = asyncio.create_task(follow_run(log_path, events))
    try:
        async with asyncio.timeout(30), aiohttp.ClientSession() as http:
            await peer.setLocalDescription(await peer.createOffer())
            offer = peer.localDescription
            async with http.post(
                offer_url, json={"sdp": offer.sdp, "type": offer.type}
            ) as response:
                response.raise_for_status()
                answer = await response.json()
            await peer.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
            await ready.wait()
        send("send-text", {"content": PROMPT})
        await asyncio.wait_for(watcher, timeout=125)
        delivered = next((entry for entry in events if entry["event"] == "delivered"), {})
        if delivered.get("mode") in {"prepared_text", "prepared_stream"}:
            await asyncio.wait_for(prepared_report_played.wait(), timeout=125)
    finally:
        if not watcher.done():
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        await sink.stop()
        await peer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offer-url", default="http://127.0.0.1:7860/api/offer")
    parser.add_argument("--log", type=Path, default=REPO_ROOT / "log/pipecat-volc-timing.log")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1 or not args.log.is_file():
        parser.error("--runs must be positive and --log must point to the running server log")
    batch_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = REPO_ROOT / "log/investigation-benchmarks" / batch_id / "runs.jsonl"
    output.parent.mkdir(parents=True)
    print(output, flush=True)

    git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True)
    dirty_files = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    return asyncio.run(run_batch(args, output, git_revision.strip(), bool(dirty_files)))


async def run_batch(args, output, git_revision, working_tree_dirty):
    failures = 0
    with output.open("w", encoding="utf-8") as report:
        for index in range(1, args.runs + 1):
            log_offset = args.log.stat().st_size
            events = []
            error = None
            try:
                await run_once(args.offer_url, args.log, events)
            except (TimeoutError, RuntimeError, aiohttp.ClientError) as exc:
                error = type(exc).__name__
            row = {
                "run": index,
                "scenario": SCENARIO,
                "git_revision": git_revision,
                "working_tree_dirty": working_tree_dirty,
                "model": "deepseek-v4-1-flash-economy-261017",
                "repository": "hahadashi/pipecat",
                "cutoff_commit": PINNED_COMMIT,
                "error": error,
                **summarize(events, PINNED_COMMIT),
                **playout_summary(args.log, log_offset),
            }
            if (
                error
                or row["outcome"] != "answer"
                or row["first_expected_patch_ms"] is None
                or row["expected_patch_cited"] is False
            ):
                failures += 1
            line = json.dumps(row)
            print(line, file=report, flush=True)
            print(line, flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
