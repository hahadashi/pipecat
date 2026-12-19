#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice Studio replay checks without personal recordings, network or API keys."""

import asyncio
import io
import json
import wave
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scripts.volcengine_replay import recordings
from scripts.volcengine_replay.__main__ import main, read_events, result_for
from scripts.volcengine_replay.checks import Event, assess, parse_line

START = [
    Event(0, "connected"),
    Event(100, "playout_stop"),  # greeting
    Event(200, "input_1"),
    Event(300, "cloud_speech_start"),
    Event(500, "asr_final"),
]
ACCEPTED = START + [Event(600, "accepted", "a", 1), Event(710, "patch_received", "a", value="aaa")]
RELEASED = ACCEPTED + [Event(1000, "released", "a", attempt=1)]
INSERT = [Event(1050, "input_2"), Event(1530, "cloud_speech_start")]
DEFERRED = RELEASED + INSERT + [Event(1531, "deferred", "a", attempt=1), Event(2500, "asr_final")]
FOREGROUND = [
    Event(3000, "playout_start"),
    Event(3200, "audio"),
    Event(4800, "playout_stop"),
]
TIME = [Event(2600, "tool_ok", value="get_current_time"), *FOREGROUND]


def report(task="a", attempt=2):
    return [
        Event(4803, "released", task, attempt=attempt),
        Event(5500, "delivered", task, attempt=attempt, value="prepared_stream"),
        Event(5800, "audio"),
        Event(6100, "ready", task, value="answer"),
        Event(6500, "synthesis_end", value="ok"),
        Event(8000, "playout_ended", task, attempt=attempt),
    ]


RECOVERED = DEFERRED + TIME + report()
CANCELLED = (
    DEFERRED
    + [Event(2600, "invalidated", version=1, value="cancel"), Event(2600, "dropped", "a")]
    + FOREGROUND
)
REPLACED = (
    DEFERRED
    + [
        Event(2600, "invalidated", version=1, value="replace"),
        Event(2600, "dropped", "a"),
        Event(2601, "accepted", "b", 2),
        Event(4200, "patch_received", "b", value="bbb"),
    ]
    + report("b")
)
POST = (
    RELEASED
    + [
        Event(1100, "delivered", "a", attempt=1),
        Event(1200, "audio"),
        Event(1300, "input_2"),
        Event(1550, "cloud_speech_start"),
        Event(1551, "interrupted", "a", attempt=1),
        Event(2500, "asr_final"),
    ]
    + TIME
)


@pytest.mark.parametrize(
    "name,events",
    [
        ("normal", ACCEPTED + report(attempt=1)),
        (
            "before-release",
            ACCEPTED
            + INSERT
            + [Event(1600, "held", "a"), Event(2500, "asr_final")]
            + TIME
            + report(attempt=1),
        ),
        ("before-frame", RECOVERED),
        ("after-frame", POST),
        ("cancel", CANCELLED),
        ("replace", REPLACED),
        ("list", START + [Event(2000, "tool_ok", value="list_commits")] + FOREGROUND),
    ],
)
def test_pass_requires_the_right_window_and_delivery_path(name, events):
    row = assess(name, events)
    assert row["status"] == "pass", row
    if name == "before-frame":
        assert row["tasks"] == row["deliveries"] == row["deferred"] == 1
        assert row["attempts"] == [1, 2]
        assert row["trigger_to_open_ms"] == 530
        assert row["release_to_first_frame_ms"] == 4500
        assert row["reply_stop_to_report_ms"] == 700


@pytest.mark.parametrize(
    "name,events,reason",
    [
        ("before-frame", RECOVERED + [Event(2900, "accepted", "a", 1)], "duplicate_investigation"),
        (
            "before-frame",
            RECOVERED + [Event(9000, "delivered", "a", attempt=3)],
            "duplicate_delivery",
        ),
        ("before-frame", DEFERRED + TIME + report(attempt=1), "revoked_attempt_delivered"),
        (
            "before-frame",
            RELEASED + INSERT + [Event(2500, "asr_final")] + TIME + report(),
            "missing_deferral",
        ),
        (
            "before-frame",
            RECOVERED[:-1] + [Event(8000, "playout_ended", "a", attempt=1)],
            "mismatched_attempt",
        ),
        (
            "before-frame",
            RECOVERED + [Event(6400, "synthesis_end", value="failed")],
            "incomplete_synthesis",
        ),
        (
            "after-frame",
            POST + [Event(8000, "released", "a", attempt=2)],
            "resumed_after_first_frame",
        ),
        (
            "cancel",
            CANCELLED + [Event(6000, "delivered", "a", attempt=1)],
            "revoked_attempt_delivered",
        ),
        ("cancel", CANCELLED + [Event(6000, "released", "a", attempt=2)], "old_report_released"),
        ("replace", REPLACED + [Event(6800, "released", "a", attempt=3)], "old_report_released"),
        (
            "replace",
            REPLACED + [Event(2700, "patch_received", "b", value="aaa")],
            "same_replacement_commit",
        ),
        ("list", ACCEPTED, "unexpected_investigation"),
        ("normal", ACCEPTED + [Event(2000, "no_audio", "a", attempt=1)], "synthesis_without_audio"),
    ],
)
def test_violations_cannot_pass(name, events, reason):
    result = assess(name, events)
    assert (result["status"], result["reason"]) == ("fail", reason)


@pytest.mark.parametrize(
    "missing", ["audio", "ready", "playout_ended", "patch_received", "tool_ok", "synthesis_end"]
)
def test_missing_evidence_is_incomplete(missing):
    events = [e for e in RECOVERED if e.kind != missing or (missing == "audio" and e.ms < 4800)]
    assert assess("before-frame", events)["status"] == "incomplete"


def test_report_must_wait_until_foreground_drains():
    events = [
        replace(e, ms=4799) if e.kind == "released" and e.attempt == 2 else e for e in RECOVERED
    ]
    assert assess("before-frame", events)["reason"] == "released_before_reply_end"


def test_timestamp_of_asr_open_not_injection_controls_window():
    # The first frame was sent after the WAV started but before the ASR detected speech.
    events = RECOVERED + [Event(1200, "delivered", "a", attempt=1)]
    result = assess("before-frame", events)
    assert (result["status"], result["window"]) == ("miss", "after-frame")
    assert assess("before-frame", ACCEPTED)["status"] == "miss"
    assert assess("before-frame", RECOVERED + [Event(6600, "connected")])["status"] == "error"


@pytest.mark.parametrize(
    "extra,reason",
    [
        ([], "no_opening"),
        ([Event(1800, "cloud_speech_start")], "cough_opened"),
        ([Event(1800, "cloud_speech_start"), Event(2200, "asr_final")], "cough_transcribed"),
    ],
)
def test_cough_is_observational(extra, reason):
    result = assess("cough", RELEASED + [Event(1600, "input_2")] + extra)
    assert (result["status"], result["reason"]) == ("observed", reason)


def test_supplement_needs_pending_intent_and_manual_review():
    pending = START + [Event(700, "lookup")] + INSERT + [Event(2500, "asr_final")]
    assert assess("supplement", pending)["status"] == "observed"
    assert assess("supplement", pending + [Event(1000, "accepted", "a", 1)])["status"] == "miss"


def test_retarget_before_admission_does_not_count_an_accepted_replacement_as_a_hit():
    pending = START + [Event(700, "lookup")] + INSERT + [Event(2500, "asr_final")]
    accepted = Event(3500, "accepted", "a", 1, value="replace")
    result = assess("retarget", pending + [accepted])
    assert result["status"] == "observed" and result["operations"] == ["replace"]
    assert assess("retarget", pending + [Event(1000, "accepted", "a", 1)])["status"] == "miss"
    assert (
        assess("retarget", pending + [accepted, Event(3600, "accepted", "b", 2)])["status"]
        == "fail"
    )
    assert assess("retarget", [e for e in pending if e.kind != "lookup"])["status"] == "miss"


def test_only_structured_log_events_are_parsed():
    prefix = "2026-12-18 10:02:03.004 | INFO     | example:log:12 - "
    message = 'investigation_benchmark {"event":"released","attempt":1,"task_id":"a","mode":"prepared_text"}'
    assert parse_line(prefix + "model quoted " + message) is None
    assert parse_line(prefix + "investigation version=1 event=result_released") is None
    assert parse_line(prefix + message).attempt == 1
    assert (
        parse_line(prefix + "voice_timing asr=stt event=cloud_speech_start audio_ms=123").kind
        == "cloud_speech_start"
    )
    assert (
        parse_line(prefix + "investigation version=4 event=invalidated reason=replace").version == 4
    )
    assert (
        parse_line(
            prefix + "volcengine_tts context=c event=synthesis_end completed=False error=x"
        ).value
        == "failed"
    )
    assert (
        parse_line(prefix + "request_tracker session=s event=tool_started tool=list_commits").kind
        == "lookup"
    )
    assert parse_line(prefix + "delegation_coordinator session=s action=UPDATE").value == "UPDATE"
    assert parse_line(prefix + "Client connected\n").kind == "connected"
    assert parse_line(prefix + "Client disconnected\n").kind == "disconnected"


def test_log_tailing_waits_for_complete_line():
    stream = io.BytesIO(
        b'2026-12-18 10:02:03.004 | INFO     | e:l:1 - investigation_benchmark {"task_id":"x",'
    )
    events = []
    read_events(stream, events)
    assert not events
    stream.seek(0, 2)
    stream.write(b'"event":"accepted","version":1}\n')
    stream.seek(0)
    read_events(stream, events)
    read_events(stream, events)
    assert len(events) == 1 and events[0].task == "x"


def _wav(path, *, channels=1, rate=16000, pcm=bytes(642)):
    with wave.open(str(path), "wb") as output:
        output.setparams((channels, 2, rate, 0, "NONE", ""))
        output.writeframes(pcm)


def test_preflight_uses_only_selected_private_clips(tmp_path, monkeypatch):
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    _wav(tmp_path / "01_调查请求.wav")
    _wav(tmp_path / "02_时间.WAV")
    _wav(tmp_path / "04_改查.wav", channels=2)
    assert main(["--case", "before-frame", "--recordings", str(tmp_path), "--check"]) == 0
    assert main(["--list"]) == 0
    with pytest.raises(ValueError, match="16 kHz"):
        recordings(tmp_path, ["replace"])
    with pytest.raises(ValueError, match="05_"):
        recordings(tmp_path, ["cancel"])
    _wav(tmp_path / "02_重复.wav")
    with pytest.raises(ValueError, match="02_"):
        recordings(tmp_path, ["before-frame"])


@pytest.mark.parametrize("pcm", [b"", bytes(640)])
def test_reject_empty_or_truncated_input(tmp_path, pcm):
    path = tmp_path / "01_input.wav"
    _wav(path, pcm=pcm)
    if pcm:
        path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError):
        recordings(tmp_path, ["normal"])


@pytest.mark.asyncio
async def test_microphone_pads_short_final_packet_and_keeps_clock():
    pytest.importorskip("aiortc")
    from scripts.volcengine_replay.client import Microphone

    events = []
    mic = Microphone(events)
    playing = asyncio.create_task(mic.play(1, b"\x01" * 642))
    await asyncio.sleep(0)
    one, two, silence = await mic.recv(), await mic.recv(), await mic.recv()
    await playing
    assert (one.pts, two.pts, silence.pts) == (0, 320, 640)
    assert two.to_ndarray().tobytes() == b"\x01\x01" + bytes(638)
    assert not silence.to_ndarray().any()
    assert [e.kind for e in events] == ["input_1"]


@pytest.mark.asyncio
async def test_no_second_recording_after_missing_trigger(monkeypatch):
    pytest.importorskip("aiortc")
    from scripts.volcengine_replay import client

    monkeypatch.setattr(client.asyncio, "sleep", AsyncMock())
    mic = SimpleNamespace(play=AsyncMock())
    args = SimpleNamespace(trigger_timeout=0)
    assert (
        await client._drive("before-frame", {1: b"a"}, mic, [], args, lambda: None)
        == "trigger_missed"
    )
    mic.play.assert_awaited_once_with(1, b"a")


def test_offline_recheck_does_not_treat_timeout_as_success(tmp_path, capsys):
    info = {"case": "before-frame", "stop": "finished"}
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(asdict(e)) + "\n" for e in RECOVERED))
    for stop, status in (
        ("finished", "pass"),
        ("timeout", "incomplete"),
        ("aborted", "incomplete"),
    ):
        info["stop"] = stop
        (tmp_path / "run.json").write_text(json.dumps(info))
        assert main(["--analyze", str(tmp_path)]) == int(status != "pass")
        assert json.loads(capsys.readouterr().out)["status"] == status
    assert (
        result_for({**info, "stop": "error", "error": "media_ended"}, RECOVERED)["status"]
        == "error"
    )


def test_rejected_target_waits_for_spoken_clarification_and_never_passes():
    prefix = "2026-12-19 00:56:14.108 | INFO     | studio:log:10 - "
    rejected = parse_line(prefix + "investigation event=target_rejected reason=target_mismatch")
    clarify = parse_line(prefix + "request_tracker event=tool_returned turn=2 stage=clarification")
    events = DEFERRED + [replace(rejected, ms=2600), replace(clarify, ms=2601)]
    assert assess("replace", events)["reason"] == "missing_invalidation"
    row = assess("replace", events + FOREGROUND)
    assert row["target_rejections"] == ["target_mismatch"]
    assert (row["status"], row["reason"]) == ("incomplete", "clarification_required")
    assert assess("replace", events + FOREGROUND + report())["status"] == "fail"


def test_warning_about_incomplete_synthesis_fails_the_report():
    warning = parse_line(
        "2026-12-19 00:56:14.108 | WARNING  | studio:log:12 - "
        "volcengine_tts context=x event=synthesis_end completed=False error=TimeoutError"
    )
    result = assess("before-frame", RECOVERED + [replace(warning, ms=6499)])
    assert (result["status"], result["reason"]) == ("fail", "incomplete_synthesis")


def test_recheck_batch_preserves_original_and_flags_one_incomplete(tmp_path, capsys):
    summary = tmp_path / "summary.jsonl"
    summary.write_text("original")
    for index, events in enumerate((RECOVERED, DEFERRED), 1):
        folder = tmp_path / f"{index:02d}-before-frame"
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps({"case": "before-frame", "stop": "finished"}))
        (folder / "events.jsonl").write_text("".join(json.dumps(asdict(e)) + "\n" for e in events))
    assert main(["--analyze", str(tmp_path)]) == 1
    assert [json.loads(line)["status"] for line in capsys.readouterr().out.splitlines()] == [
        "pass",
        "incomplete",
    ]
    assert summary.read_text() == "original"
