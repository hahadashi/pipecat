#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""One WebRTC call with a continuous 16 kHz simulated microphone."""

import asyncio
import contextlib
import json
import time
import wave
from fractions import Fraction
from uuid import uuid4

import aiohttp
import numpy as np
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler

from . import CASES
from .checks import Event, assess, first


def now_ms():
    return time.time_ns() // 1_000_000


class Microphone(AudioStreamTrack):
    """Send silence between clips, retaining the same track and RTP clock."""

    def __init__(self, events):
        super().__init__()
        self.events = events
        self.start = None
        self.pts = 0
        self.clip = None
        self.done = asyncio.Event()

    async def play(self, index, pcm):
        if self.clip is not None:
            raise RuntimeError("overlapping_clips")
        self.done.clear()
        self.clip = (index, pcm, 0)
        await self.done.wait()

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        if self.start is None:
            self.start = time.monotonic()
        await asyncio.sleep(max(0, self.start + self.pts / 16000 - time.monotonic()))
        body = bytes(640)
        if self.clip is not None:
            index, pcm, offset = self.clip
            if not offset:
                self.events.append(Event(now_ms(), f"input_{index}"))
            body = pcm[offset : offset + 640].ljust(640, b"\0")
            offset += 640
            if offset >= len(pcm):
                self.clip = None
                self.done.set()
            else:
                self.clip = (index, pcm, offset)
        frame = AudioFrame(format="s16", layout="mono", samples=320)
        frame.planes[0].update(body)
        frame.pts = self.pts
        frame.sample_rate = 16000
        frame.time_base = Fraction(1, 16000)
        self.pts += 320
        return frame


async def _receive(track, events, path):
    """Retain only activity timestamps unless explicitly asked to save decoded audio."""
    resample = AudioResampler(format="s16", layout="mono", rate=24000)
    last = 0
    with contextlib.ExitStack() as stack:
        if path:
            output = stack.enter_context(wave.open(str(path), "wb"))
            output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        with contextlib.suppress(MediaStreamError):
            while True:
                frame = await track.recv()
                for part in resample.resample(frame):
                    pcm = part.to_ndarray()
                    if path:
                        output.writeframesraw(pcm.tobytes())
                    ms = now_ms()
                    if ms - last >= 100 and np.max(np.abs(pcm.astype(np.int32))) > 128:
                        events.append(Event(ms, "audio"))
                        last = ms


async def _ping(channel):
    while True:
        if channel.readyState == "open":
            channel.send("ping")
        await asyncio.sleep(1)


async def _drive(name, clips, mic, events, args, poll):
    case = CASES[name]
    await asyncio.sleep(0.75)
    await mic.play(1, clips[case.first])
    if case.second:
        deadline = time.monotonic() + args.trigger_timeout
        while True:
            poll()
            if time.monotonic() >= deadline or (
                case.trigger == "lookup" and first(events, "accepted")
            ):
                return "trigger_missed"
            if first(events, case.trigger):
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(args.delay_ms / 1000)
        poll()
        if case.trigger == "lookup" and first(events, "accepted"):
            return "trigger_missed"
        await mic.play(2, clips[case.second])

    # Leave the connection open to detect late or duplicate deliveries. End
    # observation before tearing down the peer so disconnect is never a user cancel.
    started = time.monotonic()
    deadline = started + args.timeout
    settled = None
    while True:
        poll()
        result = assess(name, events)
        now = time.monotonic()
        if case.window == "observe":
            if now >= deadline or first(events, "playout_ended"):
                return "observed"
        elif result["status"] in ("fail", "error", "miss"):
            if result["window"] != "no-opening" or now - started >= 3:
                return "finished"
        elif result["status"] == "pass" or result["reason"] == "clarification_required":
            if settled is None:
                settled = now
            if now - settled >= args.settle:
                return "finished"
        else:
            settled = None
            # Give the data channel and decoded media a chance to catch up.
            end = first(events, "playout_ended")
            if end and now_ms() - end.ms > 2000:
                return "finished"
        if now >= deadline:
            return "timeout"
        await asyncio.sleep(0.1)


async def call(port, name, clips, events, folder, args, read_log, stats):
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    mic = Microphone(events)
    peer.addTrack(mic)
    channel = peer.createDataChannel("data")
    ready = asyncio.Event()
    greeted = asyncio.Event()
    tasks = []

    @channel.on("open")
    def opened():
        channel.send(
            json.dumps(
                {
                    "label": "rtvi-ai",
                    "type": "client-ready",
                    "id": uuid4().hex,
                    "data": {"version": "2.3.0", "about": {"library": "wav-replay"}},
                }
            )
        )

    @channel.on("message")
    def message(raw):
        try:
            msg = json.loads(raw)
        except (TypeError, ValueError):
            return
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")
        data = msg.get("data") or {}
        if kind == "bot-ready":
            ready.set()
        elif kind == "bot-stopped-speaking":
            greeted.set()
        elif kind == "llm-function-call-stopped" and isinstance(data, dict):
            tool = data.get("function_name")
            if (
                tool in ("list_commits", "get_current_time")
                and not data.get("cancelled")
                and not data.get("error")
            ):
                events.append(Event(now_ms(), "tool_ok", value=tool))
        if kind in (
            "bot-ready",
            "bot-stopped-speaking",
            "bot-started-speaking",
            "user-started-speaking",
            "user-stopped-speaking",
        ):
            events.append(Event(now_ms(), kind))

    @peer.on("track")
    def on_track(track):
        if track.kind == "audio":
            path = folder / "reply.wav" if args.save_audio else None
            tasks.append(asyncio.create_task(_receive(track, events, path)))

    def poll():
        read_log()
        if peer.connectionState in ("failed", "closed") or first(events, "disconnected"):
            raise RuntimeError("connection_lost")
        for task in tasks:
            if task.done():
                task.result()
                raise RuntimeError("media_ended")

    tasks.append(asyncio.create_task(_ping(channel)))
    try:
        async with asyncio.timeout(35), aiohttp.ClientSession() as http:
            await peer.setLocalDescription(await peer.createOffer())
            offer = peer.localDescription
            async with http.post(
                f"http://127.0.0.1:{port}/api/offer", json={"sdp": offer.sdp, "type": offer.type}
            ) as response:
                response.raise_for_status()
                answer = await response.json()
            await peer.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
            await ready.wait()
            await greeted.wait()
        poll()
        async with asyncio.timeout(
            args.trigger_timeout
            + args.timeout
            + args.delay_ms / 1000
            + 15
            + sum(len(clip) / 32000 for clip in clips.values())
        ):
            return await _drive(name, clips, mic, events, args, poll)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            for item in (await peer.getStats()).values():
                if item.type == "inbound-rtp" and item.kind == "audio":
                    stats.update(
                        packets_received=item.packetsReceived, packets_lost=item.packetsLost
                    )
        finally:
            await peer.close()
