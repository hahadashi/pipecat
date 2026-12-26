#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Measure first PCM on an isolated Voice Studio pipeline. No tools, audio output or microphone."""

import argparse
import asyncio
import os
import runpy
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "fixed": "你好，可以开始说了。",
    "short": "请用一句话解释什么是回声。",
    "story": "请用四句话讲一个小猫找月亮的故事，每句以句号结束，全篇八十字左右。",
}


async def run(rounds, cases, route, reuse_connection=True, gap_seconds=0):
    """Exercise the same foreground routing and synthesis code without starting the server."""
    from dotenv import load_dotenv
    from loguru import logger

    from pipecat.frames.frames import (
        ErrorFrame,
        LLMContextFrame,
        TTSAudioRawFrame,
        TTSSpeakFrame,
        TTSStoppedFrame,
    )
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.workers.runner import WorkerRunner

    logger.remove()
    logger.add(
        sys.stdout, format="{message}", filter=lambda r: r["message"].startswith("voice_latency ")
    )
    load_dotenv(ROOT / ".env")
    sys.path.insert(0, str(ROOT / "examples/voice"))
    try:
        app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
    finally:
        sys.path.pop(0)
    call = uuid4().hex
    processors = []
    manager = None
    if any(name != "fixed" for name in cases):
        llm = app["RoutingLLM"](
            api_key=os.environ["ARK_API_KEY"],
            base_url=app["ARK_URL"],
            settings=app["OpenAILLMService"].Settings(
                model=app["ARK_MODEL"],
                system_instruction=app["frontend_instructions"](
                    app["ToolsSchema"](standard_tools=[]), {}
                ),
                extra={"extra_body": {"thinking": {"type": "disabled"}}},
            ),
        )
        llm.call_id = call
        delivery = app["InvestigationAggregator"](LLMContext(), app["InvestigationRegistry"]())
        manager = app["InvestigationManager"](
            llm, delivery, {}, max_concurrent=2, parallel_starts=route == "buffered"
        )
        llm.investigation = manager
        processors.append(llm)
    tts = app["VolcengineTTSService"](
        api_key=os.environ["VOLCENGINE_VOICE_API_KEY"],
        speaker=os.environ["VOLCENGINE_TTS_SPEAKER"],
        reuse_connection=reuse_connection,
    )
    worker = PipelineWorker(Pipeline([*processors, tts]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    ready = asyncio.Event()
    stopped = asyncio.Event()
    received = asyncio.Event()
    errors = []

    @worker.event_handler("on_pipeline_started")
    async def started(worker, frame):
        ready.set()

    @tts.event_handler("on_before_push_frame")
    async def sink(processor, frame):
        if isinstance(frame, TTSAudioRawFrame) and (trace := frame.metadata.get("voice_latency")):
            trace("tts_pipeline_audio")
            trace("probe_pcm")
            received.set()
        elif isinstance(frame, TTSStoppedFrame):
            stopped.set()
        elif isinstance(frame, ErrorFrame):
            errors.append(type(frame).__name__)
            stopped.set()

    running = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(ready.wait(), 10)
        for turn, name in enumerate(cases * rounds, 1):
            if turn > 1 and gap_seconds:
                await asyncio.sleep(gap_seconds)
            stopped.clear()
            received.clear()
            if name == "fixed":
                frame = TTSSpeakFrame(CASES[name])
            else:
                # Use a complete input turn so the normal multi-start route is eligible.
                delivery.transcript_turn = delivery.start_user_input()
                delivery.transcript_text = CASES[name]
                await delivery.finish_user_input(delivery.current_turn, has_reply=True)
                frame = LLMContextFrame(
                    LLMContext(messages=[{"role": "user", "content": CASES[name]}])
                )
            frame.metadata["voice_latency"] = app["SpeechTrace"](call, turn, "probe_" + name)
            await worker.queue_frame(frame)
            await asyncio.wait_for(stopped.wait(), 45)
            if errors or not received.is_set():
                raise RuntimeError("No usable first audio")
    finally:
        if manager:
            await manager.close()
        await runner.cancel()
        await running


def main():
    """Require explicit opt-in before sending any fixed sample to the configured providers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=range(1, 21), default=1)
    parser.add_argument("--route", choices=("buffered", "stream"), default="buffered")
    parser.add_argument("--connection", choices=("fresh", "reuse"), default="reuse")
    parser.add_argument("--gap-seconds", type=int, default=0, help="Idle time between responses")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument(
        "--live", action="store_true", help="Send real requests to Volcengine (billable)"
    )
    args = parser.parse_args()
    if args.gap_seconds < 0:
        parser.error("--gap-seconds must be non-negative")
    cases = args.case or list(CASES)
    if not args.live:
        print(
            f"Dry run. TTS {len(cases) * args.rounds}, Ark {sum(n != 'fixed' for n in cases) * args.rounds}."
        )
        for name in cases:
            print(name, CASES[name])
        return
    try:
        asyncio.run(
            run(args.rounds, cases, args.route, args.connection == "reuse", args.gap_seconds)
        )
    except Exception as exc:
        parser.exit(
            1, f"Probe failed ({type(exc).__name__}). Check environment and timing events.\n"
        )


if __name__ == "__main__":
    main()
