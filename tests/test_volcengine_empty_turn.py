#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise empty-turn routing with real Pipecat control frames and offline Ark streams."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from examples.voice.volcengine_empty_turn import FALLBACK, RecoveryPlayback
from examples.voice.volcengine_investigation_routing import empty_turn_recovery_mode
from examples.voice.volcengine_investigations import InvestigationUserAggregator, PlaybackTTS
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallFromLLM,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.volcengine.tts import VolcengineTTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.empty_user_turn import DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from tests import test_volcengine_confirmation_playback as confirmation
from tests import test_volcengine_task_query as queries
from tests.test_volcengine_delivery import call as call
from tests.test_volcengine_delivery import play
from tests.test_volcengine_empty_turn_benchmark import modules as modules
from tests.test_volcengine_multi_start import delta, tool
from tests.test_volcengine_playback import conclusion, make_delivery
from tests.test_volcengine_routing import app as app
from tests.test_volcengine_routing import offline_bot as offline_bot
from tests.test_volcengine_task_query import say
from tests.test_volcengine_task_snapshot import admit
from tests.volcengine_frames import output_frame

confirmation_voice = confirmation.voice
query_voice = queries.voice
REPEAT = "刚才我没听清，能请你再说一次吗？"
DOWN = FrameDirection.DOWNSTREAM


def test_mode_is_opt_in():
    key = "VOLCENGINE_EMPTY_TURN_RECOVERY_MODE"
    assert empty_turn_recovery_mode({}) == empty_turn_recovery_mode({key: " "}) == "native"
    assert empty_turn_recovery_mode({key: " HANDOFF "}) == "handoff"
    with pytest.raises(ValueError, match=key):
        empty_turn_recovery_mode({key: "on"})


def params():
    return LLMUserAggregatorParams(
        user_turn_strategies=ExternalUserTurnStrategies(), user_turn_stop_timeout=0.06
    )


def empty():
    return [
        ProposedUserStartedSpeakingFrame(),
        InterimTranscriptionFrame("不完整", "user", "now"),
        ProposedUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.2),
    ]


@pytest.fixture
def llm(app, monkeypatch):
    model = app["RoutingLLM"](
        api_key="offline",
        base_url="http://127.0.0.1:1",
        settings=app["OpenAILLMService"].Settings(model="fixture", system_instruction="普通对话"),
    )
    model.call_id = "offline"
    model.chunks = say(REPEAT)
    model.responses = []
    model.closed_streams = 0

    async def stream():
        try:
            for chunk in model.responses.pop(0) if model.responses else model.chunks:
                if callable(chunk):
                    await chunk()
                elif isinstance(chunk, Exception):
                    raise chunk
                else:
                    yield chunk
        finally:
            model.closed_streams += 1

    async def create(**kwargs):
        return stream()

    monkeypatch.setattr(model._client, "with_options", Mock(return_value=model._client))
    monkeypatch.setattr(model._client.chat.completions, "create", AsyncMock(side_effect=create))
    model.run_function_calls = AsyncMock()
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
async def test_native_or_isolated_empty_turn(app, llm, modules, handoff):
    context = LLMContext(messages=[{"role": "assistant", "content": "完整的旧答案"}])
    user = app["RecoveryUserAggregator"](context, params=params(), handoff=handoff)
    down, _ = await run_test(Pipeline([user, llm]), frames_to_send=empty())
    (req,) = llm._client.chat.completions.create.await_args_list
    (start,) = [f for f in down if isinstance(f, LLMFullResponseStartFrame)]
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == [REPEAT]
    if handoff:
        assert req.kwargs == modules[0].variants("fixture", {"messages": []}, "reply")["handoff"]
        assert len(context.get_messages()) == 1
        assert start.metadata["audio_playback"].turn == 1
        assert start.metadata["voice_latency"].mode == "handoff"
        llm._client.with_options.assert_called_once_with(max_retries=0)
        llm.run_function_calls.assert_not_awaited()
    else:
        assert "audio_playback" not in start.metadata
        assert context.get_messages()[-1]["content"] == DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT


@pytest.mark.asyncio
@pytest.mark.parametrize("new_start", [True, False])
async def test_valid_speech_supersedes_recovery_even_without_new_start(app, llm, new_start):
    context = LLMContext()
    user = app["RecoveryUserAggregator"](context, params=params(), handoff=True)
    frames = empty()
    if new_start:
        frames.append(ProposedUserStartedSpeakingFrame())
    frames.extend(
        [
            TranscriptionFrame("进度如何？", "user", "now", finalized=True),
            ProposedUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.15),
        ]
    )
    down, _ = await run_test(Pipeline([user, llm]), frames_to_send=frames)
    first, second = [f for f in down if isinstance(f, LLMFullResponseStartFrame)]
    assert first.metadata["audio_playback"].cancelled
    assert "audio_playback" not in second.metadata
    assert [m["content"] for m in context.get_messages()] == ["进度如何？"]
    assert llm._client.chat.completions.create.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("idle", [True, False])
async def test_no_idle_or_repeated_prompt(app, idle):
    user = app["RecoveryUserAggregator"](LLMContext(), params=params(), handoff=True)
    before = (
        [BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), SleepFrame(sleep=0.04)]
        if idle
        else empty()
    )
    down, _ = await run_test(user, frames_to_send=before + empty())
    assert len([f for f in down if isinstance(f, LLMContextFrame)]) == int(not idle)


@pytest.mark.asyncio
@pytest.mark.parametrize("foreground", [True, False])
@pytest.mark.parametrize("state", ["before", "playing", "ended"])
async def test_only_open_started_report_allows_handoff(llm, modules, foreground, state):
    out = make_delivery()
    del out.queue_frame
    out._enqueue_reserved = AsyncMock()
    report = conclusion()
    if foreground:
        report.origin_turn = -1
        out._maybe_push_context = AsyncMock()
        await out._handle_llm_messages_append(report)
    else:
        assert await out.accept_speech(report)
    playback = report.metadata["audio_playback"]
    if state != "before":
        playback.mark_started()
    if state == "ended":
        out._finish_playback(playback)
    user = InvestigationUserAggregator(out._context, params(), out, handoff=True)
    llm.add_event_handler("on_before_push_frame", out.observe_llm_output)
    down, _ = await run_test(Pipeline([user, llm, out]), frames_to_send=empty())
    assert not out._waiting_for_reply
    create = llm._client.chat.completions.create
    if state == "before":
        create.assert_not_awaited()
        out._enqueue_reserved.assert_awaited_once()
        assert not out.registry.current.delivery.delivered
        return
    (sent,) = create.await_args_list
    fact = "report" if state == "playing" else "reply"
    assert sent.kwargs == modules[0].variants("fixture", {"messages": []}, fact)["handoff"]
    assert out.registry.current.delivery.playback_state == (
        "interrupted" if state == "playing" else "ended"
    )
    out._enqueue_reserved.assert_not_awaited()
    llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "problem",
    [
        "late_tool",
        "status",
        "legacy",
        "markup",
        "xml",
        "json",
        "partial",
        "empty",
        "blank",
        "unfinished",
        "length",
        "long",
        "changed_id",
        "wrong_index",
        "extra",
        "multiple",
        "error",
        "timeout",
    ],
)
async def test_reject_whole_bad_response_without_retry_or_tool(app, llm, problem, monkeypatch):
    chunks = say("绝不能播出。")
    if problem in {"late_tool", "status"}:
        chunks.insert(
            1, delta(tool(0, "{}", "delegate" if problem == "late_tool" else "get_task_status"))
        )
    elif problem == "legacy":
        chunks[0].choices[0].delta.function_call = Mock()
    elif problem == "markup":
        chunks.insert(1, delta(text="<｜"))
        chunks.insert(2, delta(text="DSML｜invoke>"))
    elif problem == "xml":
        chunks = say("<tool_call>delegate</tool_call>")
    elif problem == "json":
        chunks = say('{"name":"delegate","arguments":{}}')
    elif problem == "partial":
        chunks.insert(1, delta(text="<|D"))
    elif problem == "empty":
        chunks = []
    elif problem == "blank":
        chunks = say("  ")
    elif problem == "unfinished":
        chunks.pop()
    elif problem == "length":
        chunks[-1] = delta(finish="length")
    elif problem == "long":
        chunks = say("话" * 49)
    elif problem == "changed_id":
        chunks[-1].id = "other"
    elif problem == "wrong_index":
        chunks[0].choices[0].index = 1
    elif problem == "extra":
        chunks.append(delta(text="more"))
    elif problem == "multiple":
        chunks[0].choices.append(chunks[0].choices[0])
    elif problem == "error":
        chunks.insert(1, OSError("offline"))
    elif problem == "timeout":
        monkeypatch.setitem(app["RecoveryPlayback"].reply.__globals__, "TIMEOUT_SECS", 0.01)
        chunks.insert(1, asyncio.Event().wait)
    llm.chunks = chunks
    frame = LLMContextFrame(LLMContext())
    frame.metadata["empty_turn_recovery"] = app["RecoveryPlayback"](1, None)
    down, _ = await run_test(llm, frames_to_send=[frame, frame])
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == [FALLBACK]
    assert llm.closed_streams == 1
    llm._client.chat.completions.create.assert_awaited_once()
    llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["queued", "stream", "cancel"])
async def test_invalidated_request_cannot_speak_even_a_fallback(app, llm, when):
    request = app["RecoveryPlayback"](3, None)
    frame = LLMContextFrame(LLMContext())
    frame.metadata["empty_turn_recovery"] = request

    async def invalidate():
        request.revoke("disconnected")
        if when == "cancel":
            raise asyncio.CancelledError

    llm.chunks = [delta(text=REPEAT), invalidate, OSError("offline")]
    if when == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await request.reply(llm)
    else:
        if when == "queued":
            await invalidate()
        down, _ = await run_test(llm, frames_to_send=[frame])
        assert not any(isinstance(f, LLMTextFrame) for f in down)
    assert llm.closed_streams == int(when != "queued")
    llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [True, False])
async def test_user_barge_in_revokes_audio_queued_for_real_track(started):
    from pipecat.transports.smallwebrtc.transport import RawAudioTrack

    tts = PlaybackTTS(api_key="offline", speaker="offline")
    start = LLMFullResponseStartFrame()
    request = RecoveryPlayback(1, None)
    start.metadata["audio_playback"] = request
    track = RawAudioTrack(24000)
    try:
        with (
            patch.object(VolcengineTTSService, "push_frame", new_callable=AsyncMock) as output,
            patch.object(tts._audio_context_manager, "put_frame", new_callable=AsyncMock),
        ):
            await tts.process_frame(start, DOWN)
            ctx = tts._turn_context_id
            audio = TTSAudioRawFrame(bytes(960), 24000, 1, context_id=ctx)
            await tts.push_frame(audio)
            assert audio.metadata["audio_playback"] is request
            write = track.add_audio_bytes(audio.audio, interruptible_tts=True, playback=request)
            if started:
                await track.recv()
            assert request.started == started
            request.revoke("speech")
            await track.recv()
            assert write.done() and not write.result()
            assert request.started == started
            output.reset_mock()
            await tts.push_frame(TTSAudioRawFrame(bytes(960), 24000, 1, context_id=ctx))
            output.assert_not_awaited()
            await tts.push_frame(TTSStoppedFrame(context_id=ctx))
            assert ctx not in tts._playbacks
            other = TTSAudioRawFrame(bytes(960), 24000, 1, context_id="other")
            await tts.push_frame(other)
            assert "audio_playback" not in other.metadata
    finally:
        track.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["muted", "tool", "closed", "disabled"])
async def test_protected_turns_do_not_run_recovery(problem):
    out = make_delivery()
    user = InvestigationUserAggregator(out._context, params(), out, handoff=True)
    if problem == "muted":
        user._user_is_muted = True
    elif problem == "tool":
        await user._user_idle_controller.process_frame(
            FunctionCallsStartedFrame(
                function_calls=[
                    FunctionCallFromLLM(
                        function_name="list_commits", tool_call_id="id", arguments={}, context=None
                    )
                ]
            )
        )
    elif problem == "closed":
        out.registry.close()
    else:
        user._params.empty_user_turn = None
    user.push_frame = AsyncMock()
    assert not await user._maybe_recover_empty_user_turn(True)
    user.push_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_voided_inference_notifies_stop_strategy_once(app):
    user = app["RecoveryUserAggregator"](LLMContext(), params=params(), handoff=True)
    user.push_frame = AsyncMock()
    user._user_turn_controller.process_frame = AsyncMock()
    assert await user._maybe_recover_empty_user_turn(True, turn_inference=True)
    user._user_turn_controller.process_frame.assert_awaited_once_with(
        user.push_frame.await_args.args[0]
    )
    assert not await user._maybe_recover_empty_user_turn(True)
    assert user._context.get_messages() == []


@pytest.mark.asyncio
async def test_no_confirmation_or_recovery_for_unrecognized_interruption(confirmation_voice):
    voice = confirmation_voice
    audio = await confirmation.synthesize(voice, await confirmation.propose(voice))
    prompt = audio.metadata["audio_playback"]
    prompt.mark_started()
    user = InvestigationUserAggregator(voice.ctx, params(), voice.out, handoff=True)
    down, _ = await run_test(user, frames_to_send=empty())
    assert prompt.cancelled and not any(isinstance(f, LLMContextFrame) for f in down)
    assert not voice.out._waiting_for_reply
    assert len(voice.registry.active_tasks()) == 2
    assert len(voice.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [True, False])
async def test_competing_result_waits_for_private_reply_then_releases_once(call, llm, invalid):
    out = call.out
    await output_frame(out, call.a)
    await play(call, call.a)
    await output_frame(out, call.b)
    out.queue_frame.assert_not_awaited()
    del out.queue_frame
    out._enqueue_reserved = AsyncMock()
    user = InvestigationUserAggregator(out._context, params(), out, handoff=True)
    during = []

    async def during_stream():
        during.append(
            (out._enqueue_reserved.await_count, out._waiting_for_reply, out.transcript_text)
        )

    llm.chunks = [during_stream, *([delta(tool(0, "{}"))] if invalid else say(REPEAT))]
    llm.add_event_handler("on_before_push_frame", out.observe_llm_output)
    await run_test(Pipeline([user, llm, out]), frames_to_send=empty())
    await out.recheck_delivery()
    assert not out._waiting_for_reply
    out._enqueue_reserved.assert_awaited_once()
    assert out._enqueue_reserved.await_args.args[0].report.ref == call.b.ref
    assert during == [(0, True, "")]
    assert out.registry.history[0].ref == call.a.ref
    llm._client.chat.completions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_valid_query_after_handoff_keeps_normal_two_round_protocol(query_voice, llm):
    call = query_voice
    admit(call.registry, "北京", done=True, report="submitted")
    user = InvestigationUserAggregator(call.out._context, params(), call.out, handoff=True)
    llm.investigation = call.manager
    llm.responses = [say(REPEAT), queries.ask(), say("北京的已经查完了，稍后播报。")]
    frames = [
        *empty(),
        ProposedUserStartedSpeakingFrame(),
        TranscriptionFrame("北京的呢？", "user", "now", finalized=True),
        ProposedUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.2),
    ]
    down, _ = await run_test(Pipeline([user, llm]), frames_to_send=frames)
    recovery, query, answer = llm._client.chat.completions.create.await_args_list
    assert "tools" not in recovery.kwargs
    assert "get_task_status" in [t["function"]["name"] for t in query.kwargs["tools"]]
    assert "系统事件" not in str(query.kwargs)
    assert answer.kwargs["tool_choice"] == "none"
    assert answer.kwargs["messages"][-1]["role"] == "tool"
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == [
        REPEAT,
        "北京的已经查完了，稍后播报。",
    ]


@pytest.mark.asyncio
async def test_speech_during_model_stream_closes_it_without_playing_old_text(app, llm):
    user = app["RecoveryUserAggregator"](LLMContext(), params=params(), handoff=True)
    llm.responses = [[delta(text="旧回复"), asyncio.Event().wait], say("新回复")]
    frames = [
        *empty(),
        ProposedUserStartedSpeakingFrame(),
        TranscriptionFrame("再来一首诗。", "user", "now", finalized=True),
        ProposedUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.16),
    ]
    down, _ = await run_test(Pipeline([user, llm]), frames_to_send=frames)
    assert llm.closed_streams == 2
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["新回复"]


@pytest.mark.asyncio
@pytest.mark.parametrize("track", [True, False])
async def test_only_matching_output_updates_timing_and_ends_recovery(app, track):
    user = app["RecoveryUserAggregator"](LLMContext(), params=params(), handoff=True)
    user.track_confirms_playback = track
    user.push_frame = AsyncMock()
    assert await user._maybe_recover_empty_user_turn(True)
    request = user.push_frame.await_args.args[0].metadata["empty_turn_recovery"]
    request.trace = Mock()
    audio = TTSAudioRawFrame(bytes(960), 24000, 1, context_id="one")
    audio.metadata["audio_playback"] = request
    await user.observe_recovery_output(None, audio)
    assert request.started != track
    if track:
        request.mark_started()
    stop = TTSStoppedFrame(context_id="other")
    await user.observe_recovery_output(None, stop)
    assert not request.finished
    stop.metadata["audio_playback"] = request
    await user.observe_recovery_output(None, stop)
    assert request.finished
    user.revoke_recovery("speech")
    assert [c.args[0] for c in request.trace.call_args_list] == [
        "playout_start",
        "recovery_drained",
    ]


@pytest.mark.asyncio
async def test_second_call_cannot_reuse_first_calls_playback(app):
    first = app["RecoveryUserAggregator"](LLMContext(), params=params(), handoff=True)
    second = app["RecoveryUserAggregator"](LLMContext(), params=params(), handoff=True)
    for user in (first, second):
        user.push_frame = AsyncMock()
        assert await user._maybe_recover_empty_user_turn(True)
    old, new = [
        u.push_frame.await_args.args[0].metadata["empty_turn_recovery"] for u in (first, second)
    ]
    first.revoke_recovery("disconnected")
    old.mark_started()
    assert not old.started and old.cancelled and not new.cancelled
    stop = TTSStoppedFrame()
    stop.metadata["audio_playback"] = old
    await second.observe_recovery_output(None, stop)
    assert not new.finished


@pytest.mark.asyncio
@pytest.mark.parametrize("tasks", [True, False])
async def test_call_can_opt_in_with_or_without_investigations(offline_bot, monkeypatch, tasks):
    from pipecat.processors.filters.identity_filter import IdentityFilter

    setup, _, call_bot = offline_bot
    monkeypatch.setenv("VOLCENGINE_EMPTY_TURN_RECOVERY_MODE", "handoff")
    monkeypatch.setitem(setup, "PlaybackTTS", Mock(return_value=IdentityFilter()))
    await call_bot(AsyncMock(), enabled=tasks)
    user = setup["RoutingLLM"].return_value.revoke_recovery.__self__
    assert user.handoff
    assert isinstance(user, setup["InvestigationUserAggregator"]) == tasks
    setup["InvestigationTTS" if tasks else "PlaybackTTS"].assert_called_once()
