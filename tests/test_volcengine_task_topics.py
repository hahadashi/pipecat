#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Detached task descriptions and passive observations across real delegate turns."""

import io
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import pytest
from loguru import logger

from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_investigation_routing import TaskChoice
from examples.voice.volcengine_task_topics import (
    TOPIC_LIMIT,
    TaskDescription,
    literal_support,
    observe_proposal,
)
from tests.test_volcengine_multi_task_routing import ASK, WEB, Conversation


def test_detached_snapshot_and_validated_targets():
    registry = InvestigationRegistry()
    entry = registry.prepare("github_research", "请帮我在后台分析源码\n\t\u202eＡＢＣ。")
    registry.register(entry)
    entry.targets = (("org/repo", "ab12" * 10), ("bad\nsource", "a" * 40), ("org/repo", "bad"))
    view = TaskDescription.capture(entry)
    assert view.ref == entry.ref and view.task_type == entry.task_type
    assert view.topic == "源码 ABC" and view.targets == ("org/repo@ab12ab12",)
    assert "源码" not in repr(view) and "org/repo" not in repr(view)
    entry.delivery.playback_state = "playing"
    entry.delivery.delivered_attempt = 1
    assert view.playback_state == "pending" and not view.delivered
    assert TaskDescription.capture(entry).delivered
    with pytest.raises(FrozenInstanceError):
        view.topic = "other"
    registry.invalidate(entry.ref, "cancel")
    assert registry.get(view.ref) is None


def test_excerpt_keeps_endpoints_without_changing_the_worker_request():
    raw = "后台调查深圳" + "某" * 1000 + "天气"
    entry = InvestigationRegistry().prepare(WEB, raw)
    view = TaskDescription.capture(entry)
    assert len(view.topic) == TOPIC_LIMIT
    assert view.topic.startswith("深圳") and view.topic.endswith("天气") and "…" in view.topic
    assert entry.request == raw


@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("深圳那个不用了", "selected"),
        ("上海那个不用了", "other"),
        ("取消第二项，就是深圳那个", "selected"),
        ("上海继续，深圳停掉", "multiple"),
        ("天气那个不用了", "none"),
        ("第一项改查广州", "none"),
        ("不取消深圳的", "selected"),
        ("", "none"),
    ],
)
def test_literal_support_never_decides_a_speech_act(utterance, expected):
    registry = InvestigationRegistry()
    for city in ("深圳", "上海"):
        registry.register(registry.prepare(WEB, f"后台调查{city}未来三天天气"))
    descriptions = tuple(TaskDescription.capture(entry) for entry in registry.active_tasks())
    assert literal_support(utterance, descriptions, "T1") == expected
    assert literal_support(utterance, descriptions[::-1], "T1") == expected


def test_lost_choice_or_wrong_version_never_falls_back_to_a_survivor():
    registry = InvestigationRegistry()
    for city in ("深圳", "上海"):
        registry.register(registry.prepare(WEB, f"后台调查{city}天气"))
    a, b = (TaskChoice(entry.ref, WEB) for entry in registry.active_tasks())
    with patch("examples.voice.volcengine_task_topics.logger") as log:
        for obsolete in (replace(a, ref=replace(a.ref, version=99)), a):
            if obsolete == a:
                registry.invalidate(a.ref, "cancel")
            observe_proposal(
                "上海的取消", "cancel", b, (obsolete, b), registry, turn=4, matched=True
            )
            assert log.info.call_args.args[-2] == "unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,label,status,support",
    [
        ("深圳那个别查了", "T1", ASK, "selected"),
        ("深圳那个别查了", "T2", ASK, "other"),
        ("取消天气调查", "T1", ASK, "none"),
        ("取消第一项", "T1", "cancelled", "none"),
        ("取消第二项", "T1", ASK, "none"),
        ("取消第一项", None, ASK, "unavailable"),
    ],
)
async def test_observation_cannot_grant_or_deny_a_mutation(text, label, status, support):
    call = Conversation()
    messages = io.StringIO()
    sink = logger.add(
        messages, format="{message}", filter=lambda r: "task_reference_" in r["message"]
    )
    try:
        await call.start(WEB, "后台调查深圳天气")
        await call.start(WEB, "后台调查上海天气")
        before = call.manager.routing_state()
        assert "深圳" not in before and "上海" not in before
        receipt = await call.ask(text, "cancel", investigation_ref=label)
        assert receipt["status"] == status
        events = messages.getvalue()
        assert events.count("event=task_reference_observed") == 1
        assert f"turn={call.out.current_turn} operation=cancel" in events
        assert f"literal={support} reference_matched={status == 'cancelled'}" in events
        assert text not in events and "深圳" not in events and "上海" not in events
        if status == ASK:
            assert before == call.manager.routing_state()
        else:
            assert [t.ref.label for t in call.registry.active_tasks()] == ["T2"]
    finally:
        logger.remove(sink)
        await call.manager.close()


@pytest.mark.asyncio
async def test_observation_failure_does_not_change_valid_cancellation_or_log_exception_text():
    call = Conversation()
    try:
        await call.start(WEB, "后台调查深圳天气")
        with (
            patch.object(TaskDescription, "capture", side_effect=ValueError("private")),
            patch("examples.voice.volcengine_task_topics.logger") as log,
        ):
            result = await call.ask("取消第一项", "cancel", investigation_ref="T1")
            assert result["status"] == "cancelled"
            log.warning.assert_called_once_with(
                "investigation event=task_reference_observation_failed"
            )
    finally:
        await call.manager.close()


@pytest.mark.asyncio
async def test_single_mode_and_stale_inference_do_not_invoke_observer():
    with patch("examples.voice.volcengine_investigations.observe_proposal") as observe:
        for capacity in (1, 2):
            call = Conversation(capacity)
            try:
                await call.start(WEB)
                if capacity == 1:
                    assert (await call.ask("取消", "cancel"))["status"] == "cancelled"
                else:
                    await call.say("取消第一项")
                    with call.manager.inference_scope():
                        await call.say("等一下")
                        assert (await call.invoke("cancel", investigation_ref="T1"))[
                            "status"
                        ] == "stale_request"
            finally:
                await call.manager.close()
        observe.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,proposal,retire",
    [
        ("取消第二项，就是查深圳那个。", "T2", False),
        ("把 T1 上海天气调查改查广州。", "T1", False),
        ("你刚才有没有取消第二项？", "T2", False),
        ("深圳那个不用查了。", "T2", True),
        ("你刚才取消第一项了吗？", "T1", False),
        ("你是不是已经把第二项停掉了？", "T2", False),
        ("取消第一项，也就是合成那一项。", "T1", False),
    ],
)
async def test_observer_preserves_receipts_even_for_unsafe_model_proposals(text, proposal, retire):
    """Compare with observation disabled, without enshrining an unsafe receipt as correct."""

    async def exercise():
        call = Conversation()
        try:
            topics = ("语音识别", "语音合成") if "合成" in text else ("深圳天气", "上海天气")
            for topic in topics:
                assert (await call.start(WEB, "后台调查" + topic))["status"] == "delegated"
            if retire:
                assert (await call.ask("取消T1", "cancel", investigation_ref="T1"))[
                    "status"
                ] == "cancelled"
            if "改查" in text:
                receipt = await call.ask(
                    text,
                    "replace",
                    investigation_ref=proposal,
                    task_type=WEB,
                    request="调查广州天气",
                )
            else:
                receipt = await call.ask(text, "cancel", investigation_ref=proposal)
            return receipt, [(e.ref.label, e.request) for e in call.registry.active_tasks()]
        finally:
            await call.manager.close()

    with patch("examples.voice.volcengine_investigations.observe_proposal"):
        control = await exercise()
    assert await exercise() == control
