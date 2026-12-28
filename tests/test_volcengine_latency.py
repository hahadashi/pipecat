#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline regressions for Voice Studio's first-audio timing and local log reader."""

import asyncio
import json
import runpy
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from examples.voice.volcengine_latency import SpeechTrace
from examples.voice.volcengine_multi_start import route_starts
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.volcengine import tts
from tests.test_volcengine_playback import conclusion, interrupt_with_poem, make_delivery
from tests.test_volcengine_routing import app as app

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/voice-studio"
reader = runpy.run_path(str(SCRIPTS / "latency.py"))


@pytest.fixture
def events():
    rows = []
    handle = logger.add(
        lambda msg: rows.append(msg.record["message"]),
        filter=lambda r: r["message"].startswith("voice_latency "),
    )
    try:
        yield rows
    finally:
        logger.remove(handle)


def unpack(lines):
    return [json.loads(line.split(" ", 1)[1]) for line in lines]


@pytest.mark.asyncio
@pytest.mark.parametrize("buffered", [True, False])
async def test_raw_output_precedes_routing_without_changing_chunks(buffered, events):
    trace = SpeechTrace("call", 1, "answer")
    parts = []
    closed = False

    async def generate():
        nonlocal closed
        try:
            for text in [" ", "隐藏信息。", "第二句。", None]:
                delta = SimpleNamespace(content=text, tool_calls=None)
                part = SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)
                parts.append(part)
                yield part
        finally:
            closed = True

    trace("llm_request_started", route="buffered" if buffered else "stream")
    stream = trace.observe(generate())
    if buffered:
        manager = SimpleNamespace(
            inference_current=lambda: True, registry=SimpleNamespace(closed=False)
        )
        stream = route_starts(stream, manager)
    seen = []
    async for part in stream:
        seen.append(part)
        if (part.choices[0].delta.content or "").strip():
            trace("llm_route_released")
    names = [i["event"] for i in unpack(events)]
    assert (names.index("llm_stream_end") < names.index("llm_route_released")) == buffered
    assert names.index("llm_raw_first_text") < names.index("llm_route_released")
    assert names.count("llm_raw_first_text") == names.count("llm_first_sentence") == 1
    assert all(a is b for a, b in zip(seen, parts, strict=True))
    assert closed and "隐藏信息" not in "".join(events)


@pytest.mark.asyncio
async def test_cancelled_stream_closes_without_claiming_the_end(events):
    class Provider:
        close = AsyncMock()

        async def __aiter__(self):
            delta = SimpleNamespace(content="half", tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
            await asyncio.Event().wait()

    source = Provider()
    stream = SpeechTrace("a", 1, "answer").observe(source)
    await anext(stream)
    await stream.aclose()
    source.close.assert_awaited_once()
    assert [i["event"] for i in unpack(events)] == ["llm_raw_first_text", "llm_stream_interrupted"]


@pytest.mark.asyncio
async def test_playout_clock_and_report_isolation(app, events):
    llm = object()
    publish = AsyncMock()
    observer = app["VoiceTimingObserver"](SimpleNamespace(name="stt"), llm, publish)

    async def push(frame, ms):
        await observer.on_push_frame(
            SimpleNamespace(
                frame=frame,
                timestamp=ms * 1_000_000,
                first_push=True,
                direction=FrameDirection.DOWNSTREAM,
                destination=llm,
            )
        )

    await push(VADUserStoppedSpeakingFrame(stop_secs=0.2), 500)
    await push(LLMContextFrame(LLMContext()), 600)
    await push(LLMTextFrame("hello"), 700)
    audio = TTSAudioRawFrame(bytes(960), 24000, 1)
    audio.metadata["voice_latency"] = SpeechTrace("a", 1, "answer")
    await push(audio, 800)
    await push(BotStartedSpeakingFrame(), 830)
    for report in (True, False):
        other = TTSAudioRawFrame(bytes(960), 24000, 1)
        other.metadata["voice_latency"] = SpeechTrace(
            "a", 2, "prepared_text" if report else "answer"
        )
        if report:
            other.metadata["audio_playback"] = object()
        await push(other, 850)
        if not report:
            await push(InterruptionFrame(), 860)
        await push(BotStartedSpeakingFrame(), 900)
    starts = [e for e in unpack(events) if e["event"] == "playout_start"]
    assert len(starts) == 1
    assert starts[0]["speech_to_playout_ms"] == 530
    assert starts[0]["before_llm_ms"] == 300
    assert starts[0]["first_input_to_text_ms"] == 100
    assert publish.await_args.args[0]["total_ms"] == 530


@pytest.mark.asyncio
async def test_track_attempts_are_independent_and_stale_audio_does_not_count(events):
    delivery = make_delivery()
    delivery.latency_call_id = "call"
    report = conclusion()
    assert await delivery.accept_speech(report)
    retry = await interrupt_with_poem(delivery)
    assert await delivery.accept_speech(retry)
    report.metadata["audio_playback"].mark_started()
    retry.metadata["audio_playback"].mark_started()
    retry.metadata["audio_playback"].mark_started()
    samples = reader["read_samples"](events)
    assert [(s["attempt"], s["outcome"]) for s in samples] == [(1, "deferred"), (2, "started")]
    assert samples[0]["reply_id"] != samples[1]["reply_id"]
    assert "release_to_start_ms" in samples[1]["metrics"] and not samples[0]["metrics"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["success", "silent", "reject", "cancel"])
async def test_tts_handshake_and_first_packet_only(ending, events):
    service = tts.VolcengineTTSService(api_key="test", speaker="test")
    service._turn_context_id = "x"
    service._turn_timing = SpeechTrace("call", 0, "greeting")
    service._sample_rate = 24000
    service.create_task = asyncio.create_task
    service.append_to_audio_context = AsyncMock()
    service.remove_audio_context = AsyncMock()
    service.start_tts_usage_metrics = AsyncMock()
    service.push_error = AsyncMock()
    socket = AsyncMock()
    replies = [(tts._CONNECTION_STARTED, "connection", b""), (tts._SESSION_STARTED, "session", b"")]
    if ending == "success":
        replies.extend([(tts._AUDIO, "session", bytes(960))] * 2)
    if ending == "reject":
        replies[1] = (tts._SESSION_STARTED, "other", b"")
    replies.append((tts._SESSION_FINISHED, "session", b""))

    async def send(text):
        async for _ in service.run_tts(text, "x"):
            pass

    with (
        patch.object(
            tts,
            "connect_voice",
            AsyncMock(
                return_value=socket,
                side_effect=asyncio.CancelledError if ending == "cancel" else None,
            ),
        ),
        patch.object(tts, "uuid4", side_effect=["connection", "session"]),
        patch.object(tts, "_receive", side_effect=replies),
    ):
        if ending == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await send("hidden")
        else:
            await send("hidden")
        if ending in ("success", "silent"):
            session = service._sessions["x"]
            await send("another")
            await session.receiver
    names = [i["event"] for i in unpack(events)]
    assert names[:2] == ["tts_text_ready", "tts_connect_started"]
    if ending == "success":
        assert names[2:] == [
            "tts_connect_ready",
            "tts_connection_ack",
            "tts_session_started",
            "tts_first_text_sending",
            "tts_first_text_sent",
            "tts_first_pcm_received",
            "tts_audio_released",
        ]
        first, second = service.append_to_audio_context.await_args_list
        assert first.args[1].metadata["voice_latency"] is service._turn_timing
        assert "voice_latency" not in second.args[1].metadata
    else:
        assert (
            names[-1]
            == {"reject": "tts_error", "silent": "tts_no_audio", "cancel": "tts_interrupted"}[
                ending
            ]
        )
        assert "tts_first_pcm_received" not in names
    assert "hidden" not in "".join(events)


def line(event, ms, *, call="a", reply="x", mode="answer", **extra):
    data = dict(
        call_id=call, reply_id=reply, mode=mode, event=event, time_ns=ms * 1_000_000, **extra
    )
    return "voice_latency " + json.dumps(data)


def test_connection_metrics_do_not_invent_handshakes_or_hide_retries():
    lines = [
        line("tts_text_ready", 1),
        line("tts_reuse_started", 2),
        line("tts_session_started", 12, connection="reused"),
        line("tts_first_text_sending", 13),
        line("playout_start", 30),
        line("tts_text_ready", 31, reply="y"),
        line("tts_reuse_started", 32, reply="y"),
        line("tts_reuse_failed", 40, reply="y"),
        line("tts_connect_started", 41, reply="y"),
        line("tts_connect_ready", 61, reply="y"),
        line("tts_connection_ack", 65, reply="y"),
        line("tts_session_started", 70, reply="y", connection="fallback"),
        line("tts_first_text_sending", 71, reply="y"),
        line("playout_start", 80, reply="y"),
        line("playout_start", 90, reply="legacy"),
    ]
    rows = reader["read_samples"](lines)
    groups = reader["summarize"](rows, by_connection=True)
    assert "answer/direct/unknown" in groups
    assert rows[0]["metrics"] == {"session_ack_ms": 10, "tts_setup_ms": 12, "tts_to_start_ms": 29}
    assert rows[1]["metrics"]["session_ack_ms"] == 5
    assert rows[1]["metrics"]["reuse_failure_ms"] == 8
    assert rows[1]["metrics"]["tts_setup_ms"] == 40
    assert reader["summarize"](rows)["answer/direct"]["metrics"]["ws_connect_ms"]["n"] == 1


def test_metrics_keep_distinct_clocks_denominators_and_routes():
    lines = [
        "noise",
        "voice_latency {bad}",
        line("llm_input", 2),
        line("llm_request_started", 3, route="buffered"),
        line("llm_input", 3, call="b"),
        line("llm_raw_first_text", 13),
        line("llm_route_released", 43),
        line("llm_route_released", 45),
        line("tts_first_pcm_received", 5),
        line("tts_text_ready", 44),
        line("playout_start", 93),
        line("tts_interrupted", 120),
        line("llm_raw_tool", 13, reply="t"),
        line("llm_stream_end", 23, reply="t"),
        line("tts_error", 122, reply="e"),
        line("llm_input", 123, reply="r"),
        line("playout_start", 125, reply="r", mode="receipt"),
    ]
    samples = reader["read_samples"](lines, call_id="a")
    assert len(samples) == 4
    stats = reader["summarize"](samples)
    metrics = stats["answer/buffered"]["metrics"]
    assert metrics["llm_ttft_ms"]["mean"] == 10
    assert metrics["raw_to_route_ms"]["p50"] == 30
    assert metrics["input_to_start_ms"]["mean"] == 91
    assert "tts_to_pcm_ms" not in metrics
    assert stats["receipt/direct"]["metrics"]["input_to_start_ms"]["mean"] == 2
    assert stats["answer/direct"]["counts"] == {"tool_only": 1, "failed": 1}
    assert reader["read_samples"](lines, call_id="b")[0]["outcome"] == "incomplete"


def test_legacy_and_current_records_never_pool_or_join_wrong_versions():
    def benchmark(name, ms, **fields):
        return "2026-12-26 02:00:00.111 | INFO - investigation_benchmark " + json.dumps(
            dict(event=name, time_ns=ms * 1_000_000, task_id="id", **fields)
        )

    report = dict(mode="foreground_llm", attempt=2)
    lines = [
        benchmark("ready", 1),
        benchmark("worker_exited", 3, version=1),
        benchmark("released", 10, **report),
        benchmark("delivered", 60, **report),
        line("result_released", 20, task_id="id", version=2, **report),
        line("result_delivered", 80, task_id="id", version=2, **report),
    ]
    (legacy,) = reader["read_samples"](lines, legacy=True)
    assert legacy["metrics"]["release_to_start_ms"] == 50
    assert legacy["metrics"]["worker_to_start_ms"] == 57
    (new,) = reader["read_samples"](lines)
    assert new["metrics"]["release_to_start_ms"] == 60
    assert "worker_to_start_ms" not in new["metrics"]
    assert "ready_to_start_ms" not in new["metrics"]
    assert not reader["read_samples"](lines, legacy=True, until="2026-12-26 02:00:00")


@pytest.mark.asyncio
async def test_isolated_probe_runs_real_pipeline_with_offline_providers(monkeypatch, events):
    pytest.importorskip("aiortc")
    from tests.test_volcengine_delegation_feedback import chunks

    for key in ("ARK_API_KEY", "VOLCENGINE_VOICE_API_KEY", "VOLCENGINE_TTS_SPEAKER"):
        monkeypatch.setenv(key, "offline")
    probe = runpy.run_path(str(SCRIPTS / "latency-probe.py"))

    async def synthesize(service, text, context_id):
        trace = service._timing_for(context_id)
        trace("tts_text_ready")
        frame = TTSAudioRawFrame(bytes(960), 24000, 1, context_id=context_id)
        frame.metadata["voice_latency"] = trace
        yield frame
        await service.remove_audio_context(context_id)

    async def create(**kw):
        assert not kw.get("tools")
        return chunks(("说话。", "下一句。"), 1)

    monkeypatch.setattr(tts.VolcengineTTSService, "run_tts", synthesize)
    with (
        patch("dotenv.load_dotenv", return_value=False),
        patch.object(logger, "remove"),
        patch.object(logger, "add"),
        patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=create),
    ):
        await asyncio.wait_for(probe["run"](1, ["fixed", "short"], "buffered"), 6)
    rows = reader["read_samples"](events)
    assert Counter(s["group"] for s in rows) == {"probe_fixed/direct": 1, "probe_short/buffered": 1}
    assert all(s["outcome"] == "probe" for s in rows)
    assert all("tts_to_start_ms" not in s["metrics"] for s in rows)


def test_nearest_rank_and_incomplete_samples():
    lines = []
    for n in range(1, 21):
        lines.append(line("tts_text_ready", 1, reply=str(n)))
        lines.append(line("playout_start", 1 + n, reply=str(n)))
    lines.append(line("tts_text_ready", 10, reply="unfinished"))
    rows = reader["read_samples"](lines)
    group = reader["summarize"](rows)["answer/direct"]
    assert group["counts"] == {"started": 20, "incomplete": 1}
    assert group["metrics"]["tts_to_start_ms"] == dict(n=20, mean=10.5, p50=10, p95=19)


def test_probe_defaults_to_dry_run(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["latency-probe.py", "--case", "fixed", "--rounds", "2"])
    with patch("asyncio.run") as run, patch("dotenv.load_dotenv") as load:
        runpy.run_path(str(SCRIPTS / "latency-probe.py"), run_name="__main__")
    assert "Dry run. TTS 2, Ark 0" in capsys.readouterr().out
    load.assert_not_called()
    run.assert_not_called()


def test_status_query_intervals_include_both_rounds_and_do_not_count_as_tool_only():
    times = {
        "llm_request_started": 0,
        "llm_raw_tool": 30,
        "llm_stream_end": 100,
        "task_query_started": 110,
        "task_query_stream_end": 300,
    }
    events = {k: dict(time_ns=t * 10**6, mode="answer", route="query") for k, t in times.items()}
    assert reader["_sample"](events, {})["outcome"] == "incomplete"
    events["playout_start"] = dict(time_ns=400 * 10**6, mode="answer")
    sample = reader["_sample"](events, {})
    assert sample["metrics"]["llm_stream_ms"] == 100
    assert sample["metrics"]["task_query_reply_ms"] == 190
    assert sample["metrics"]["task_query_total_ms"] == 300
