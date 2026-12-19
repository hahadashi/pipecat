#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice Studio microphone replay scenarios. The first two digits identify local WAV files."""

import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    description: str
    first: int = 1
    second: int | None = None
    trigger: str = ""
    window: str = ""


CASES = {
    "normal": Scenario("调查一次，完整汇报"),
    "before-release": Scenario("受理后插问时间，答完再汇报", 1, 2, "accepted", "before-release"),
    "before-frame": Scenario(
        "放行后插问时间，首帧前暂缓并重新汇报", 1, 2, "released", "before-frame"
    ),
    "after-frame": Scenario("首帧后插问时间，打断且不续播", 1, 2, "delivered", "after-frame"),
    "cancel": Scenario("首帧前取消，旧结果不播", 1, 5, "released", "before-frame"),
    "replace": Scenario("首帧前改查，只播新版本", 1, 4, "released", "before-frame"),
    "list": Scenario("普通提交列表查询，不启动后台调查", 6),
    "cough": Scenario("观察放行后咳嗽的开口和转写", 1, 7, "released", "observe"),
    "retarget": Scenario("观察前台查列表时改查第一笔", 1, 4, "lookup", "observe"),
    "supplement": Scenario("观察前台查列表时补充调查要求", 1, 3, "lookup", "observe"),
}


def recordings(directory: Path, cases: list[str]) -> dict[int, bytes]:
    """Read only selected clips. Reject ambiguous numbers and short reads before any call."""
    clips = {}
    for name in cases:
        case = CASES[name]
        for number in (case.first, case.second):
            if number is None or number in clips:
                continue
            paths = [p for p in directory.glob(f"{number:02d}_*") if p.suffix.lower() == ".wav"]
            if len(paths) != 1:
                raise ValueError(f"需要唯一的 {number:02d}_*.wav，找到 {len(paths)} 个")
            with wave.open(str(paths[0]), "rb") as audio:
                frames = audio.getnframes()
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                    1,
                    2,
                    16000,
                ):
                    raise ValueError(f"{number:02d} 需要 16 kHz、单声道、16 位 PCM WAV")
                pcm = audio.readframes(frames)
                if not pcm or len(pcm) != frames * 2:
                    raise ValueError(f"{number:02d} 录音为空或不完整")
                clips[number] = pcm
    return clips
