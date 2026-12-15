#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Benchmark the running voice studio with fixed RTVI text and real backend calls."""

import argparse
import asyncio
import json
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
    return {
        "task_id": events[0]["task_id"] if events else None,
        "outcome": next((entry["outcome"] for entry in events if entry["event"] == "ready"), None),
        "delivery": next(
            (entry["event"] for entry in events if entry["event"] in {"delivered", "dropped"}), None
        ),
        "tool_calls": len(calls),
        "tool_calls_by_name": dict(Counter(entry["tool"] for entry in calls)),
        "repeated_calls": len(calls) - len(unique_calls),
        "cancelled_tools": sum(entry["event"] == "tool_cancelled" for entry in events),
        "first_expected_patch_ms": elapsed(started, patch),
        "first_candidate_output_ms": elapsed(started, time_of("candidate_output")),
        "result_ready_ms": elapsed(started, ready),
        "expected_patch_to_ready_ms": elapsed(patch, ready),
        "ready_to_delivery_ms": elapsed(ready, time_of("delivered")),
        "was_held": time_of("held") is not None,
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
                if entry["event"] in {"delivered", "dropped"}:
                    return


async def run_once(offer_url, log_path, events):
    peer = RTCPeerConnection()
    peer.addTrack(AudioStreamTrack())
    sink = MediaBlackhole()
    channel = peer.createDataChannel("data")
    ready = asyncio.Event()

    def send(message_type, data):
        channel.send(
            json.dumps({"label": "rtvi-ai", "type": message_type, "id": uuid4().hex, "data": data})
        )

    @channel.on("open")
    def on_open():
        send("client-ready", {"version": "2.3.0", "about": {"library": SCENARIO}})

    @channel.on("message")
    def on_message(message):
        try:
            data = json.loads(message)
        except ValueError:
            return
        if isinstance(data, dict) and data.get("type") == "bot-ready":
            ready.set()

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
            }
            if error or row["outcome"] != "answer" or row["first_expected_patch_ms"] is None:
                failures += 1
            line = json.dumps(row)
            print(line, file=report, flush=True)
            print(line, flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
