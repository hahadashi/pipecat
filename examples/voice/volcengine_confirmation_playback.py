#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""One interruptible confirmation question or expiry notice on the foreground channel."""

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


class ConfirmationPlayback(AudioPlayback):
    """Bind a single TTS context to its exact state snapshot until the output drains."""

    def __init__(self, actions: PendingActionManager, source: PendingTaskAction | ActionEnd):
        """Create a playback token shared with the output track.

        Args:
            actions: Owner of the proposal and its deadlines.
            source: A bound question or an already ended no-response event.
        """
        super().__init__(self._first_frame)
        self.actions = actions
        self.submitted = False
        self.question = source if isinstance(source, PendingTaskAction) else None
        self.notice = source if isinstance(source, ActionEnd) else None
        self.turn = source.question_turn if isinstance(source, PendingTaskAction) else source.turn
        self.kind = "question" if self.question else "timeout"
        self.text = (
            _question(self.question) if self.question else "我还没收到你的确认，先保持原来的安排。"
        )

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
        return self.notice is not None and self.actions.can_announce_timeout(self.notice)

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
