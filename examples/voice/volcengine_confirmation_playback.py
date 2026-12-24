#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Interruptible confirmation questions, expiry notices and task receipts."""

from dataclasses import dataclass

from loguru import logger

from pipecat.frames.frames import TTSSpeakFrame
from pipecat.transports.base_output import AudioPlayback

if __package__:
    from .volcengine_pending_action import ActionEnd, PendingActionManager, PendingTaskAction
else:
    from volcengine_pending_action import ActionEnd, PendingActionManager, PendingTaskAction


def _question(action: PendingTaskAction) -> str:
    target = next(item for item in action.candidates if item.ref == action.selected_ref)
    topic = target.topic
    if not topic or any(
        item.topic == topic and item.ref != target.ref for item in action.candidates
    ):
        topic = f"第{target.ref.version}项调查{topic}"
    change = "取消" if not action.replacement else "改为" + action.replacement.request
    return f"{topic}，确认{change}吗？"


@dataclass(frozen=True, slots=True)
class ConfirmationFeedback:
    """Speech derived from a manager receipt. No execution rights or model-generated text."""

    turn: int
    text: str

    @classmethod
    def from_receipt(cls, turn: int, receipt: dict):
        """Only completed changes may announce a cancellation or a new admission."""
        status = receipt["status"]
        if status == "cancelled":
            text = f"已取消第{receipt['version']}项调查。"
        elif status == "delegated":
            text = f"第{receipt['replaced_ref'][1:]}项已改查，新调查是第{receipt['version']}项。"
        elif status == "rejected":
            text = "好的，先保持原来的安排。"
        elif status == "unclear":
            text = "我还没确认你的意思，先保持原来的安排。"
        elif status == "stale_request":
            text = "这次操作已失效，没有更改调查。"
        elif status == "target_required":
            text = "我没能确定调查目标，这次没有更改。"
        elif status == "multi_task_change_disabled":
            text = "多项调查并行时暂不支持取消或改查，这次没有变更。"
        elif status == "execution_failed":
            text = "这次操作没能完成，原调查没有变更。"
        elif status == "unknown":
            text = "暂时无法确认操作结果，请核对当前调查状态。"
        elif status == "not_executed" and receipt.get("reason") == "target_delivered":
            text = "这项调查已经开始汇报，刚才没有执行变更。"
        elif status == "not_executed" and receipt.get("reason") == "no_response":
            text = "刚才的确认已超时，没有执行变更。"
        elif status == "not_executed" and receipt.get("reason"):
            text = "刚才的确认已失效，没有执行变更。"
        else:
            text = "这次没有执行变更，请重新说明要操作的调查。"
        return cls(turn, text)


class ConfirmationPlayback(AudioPlayback):
    """Bind a single TTS context to its exact state snapshot until the output drains."""

    def __init__(
        self,
        actions: PendingActionManager,
        source: PendingTaskAction | ActionEnd | ConfirmationFeedback,
    ):
        """Create a playback token shared with the output track.

        Args:
            actions: Owner of the proposal and its deadlines.
            source: A bound question, a no-response event or a final task receipt.
        """
        super().__init__(self._first_frame)
        self.actions = actions
        self.submitted = False
        self.question = source if isinstance(source, PendingTaskAction) else None
        self.notice = source if isinstance(source, ActionEnd) else None
        self.turn = source.question_turn if isinstance(source, PendingTaskAction) else source.turn
        if isinstance(source, ConfirmationFeedback):
            self.kind, self.text = "feedback", source.text
        elif self.question:
            self.kind, self.text = "question", _question(self.question)
        else:
            self.kind, self.text = "timeout", "我还没收到你的确认，先保持原来的安排。"

    def frame(self) -> TTSSpeakFrame:
        """Keep text out of chat history until output confirms complete playout."""
        frame = TTSSpeakFrame(
            self.text, append_to_context=False, text_type=f"task-confirmation-{self.kind}"
        )
        frame.metadata["audio_playback"] = self
        return frame

    def valid(self) -> bool:
        """Revalidate the queued token before synthesis and before output."""
        if self.cancelled:
            return False
        if self.question:
            return self.actions.pending is self.question
        return self.notice is None or self.actions.can_announce_timeout(self.notice)

    def _first_frame(self, _playback: AudioPlayback) -> None:
        if not self.valid():
            self.cancelled = True
            return
        if self.question:
            playing = self.actions.question_started(self.question)
            if not playing:
                self.cancelled = True
                return
            self.question = playing
        self.log("first_frame")

    def finish(self, *, failed: bool = False) -> bool:
        """Only a matching output stop after a real first frame opens the reply window."""
        played = self.started and not failed and self.valid()
        if self.question:
            finished = self.actions.question_finished(self.question, played=played)
            played = played and finished is not None
        self.cancelled = not played
        self.log("finished" if played else "failed")
        return played

    def log(self, event: str) -> None:
        """Record timing boundaries without the transcript or task contents."""
        logger.info("task_confirmation turn={} speech={} event={}", self.turn, self.kind, event)
