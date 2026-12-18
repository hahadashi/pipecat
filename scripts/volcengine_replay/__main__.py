#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Run from the repository root with python -m scripts.volcengine_replay --help."""

import argparse
import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
import wave
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from . import CASES, recordings
from .checks import Event, assess, parse_line

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "log" / "voice-replay"


def _environment(mode):
    from dotenv import dotenv_values

    env = {
        k: v for k, v in dotenv_values(ROOT / ".env", encoding="utf-8-sig").items() if v is not None
    }
    env.update(os.environ)
    required = (
        "VOLCENGINE_VOICE_API_KEY",
        "VOLCENGINE_TTS_SPEAKER",
        "ARK_API_KEY",
        "GITHUB_PERSONAL_ACCESS_TOKEN",
    )
    missing = [key for key in required if not env.get(key, "").strip()]
    if missing:
        raise ValueError("缺少配置 " + ", ".join(missing))
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").exists():
        env.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")
    env.update(
        PYTHON_DOTENV_DISABLED="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        VOLCENGINE_BACKEND_AGENT="1",
        VOLCENGINE_PENDING_INTENT_MODE="observe",
        VOLCENGINE_INTENT_ARBITRATION_MODE="observe",
        VOLCENGINE_DELEGATION_COORDINATOR_MODE=mode,
    )
    return env


def read_events(stream, events):
    """Do not consume partial writes, including a split UTF-8 sequence."""
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(position)
            return
        if event := parse_line(line.decode("utf-8", errors="replace")):
            events.append(event)


@asynccontextmanager
async def studio(folder, env, events):
    # Scope every task and playback event to one call, even across repeated runs.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    path = folder / "server.log"
    with path.open("xb") as output:
        server = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            "-u",
            str(ROOT / "examples/voice/volcengine-cascade.py"),
            "-t",
            "webrtc",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            env=env,
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        with path.open("rb") as stream:
            async with asyncio.timeout(90):
                github = False
                while True:
                    if server.returncode is not None:
                        raise RuntimeError("startup_failed")
                    position = stream.tell()
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        stream.seek(position)
                        await asyncio.sleep(0.05)
                        continue
                    if b"Voice studio backend tasks:" in line and b"github_research" in line:
                        github = True
                    if f"Uvicorn running on http://127.0.0.1:{port} ".encode() in line:
                        if not github:
                            raise RuntimeError("github_research_unavailable")
                        break

            def poll():
                read_events(stream, events)
                if server.returncode is not None:
                    raise RuntimeError("server_exited")

            yield port, poll
    finally:
        if server.returncode is None:
            server.terminate()
            try:
                await asyncio.wait_for(server.wait(), 10)
            except TimeoutError:
                server.kill()
                await server.wait()


def result_for(info, events):
    result = assess(info["case"], events)
    if info["stop"] == "aborted":
        result.update(status="incomplete", reason="aborted")
    elif info["stop"] == "error":
        result.update(status="error", reason=info["error"])
    elif info["stop"] == "timeout" and result["status"] == "pass":
        result.update(status="incomplete", reason="observation_cut_short")
    return result


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def dump(obj):
    return json.dumps(obj, ensure_ascii=False)


async def run(args, names, clips, env):
    from .client import call

    root = OUTPUT / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    root.mkdir(mode=0o700, parents=True)
    print("本地报告", root, flush=True)
    exec_info = {
        "revision": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "mode": args.mode,
        "save_audio": args.save_audio,
        "pcm_sha256": {key: hashlib.sha256(clip).hexdigest() for key, clip in clips.items()},
        "delay_ms": args.delay_ms,
        "timeout": args.timeout,
        "trigger_timeout": args.trigger_timeout,
        "settle": args.settle,
    }
    counts = Counter()
    for index, name in enumerate(names * args.repeat, 1):
        folder = root / f"{index:02d}-{name}"
        folder.mkdir(mode=0o700)
        print(f"[{index}/{len(names) * args.repeat}] {name}  {CASES[name].description}", flush=True)
        events = []
        info = {
            **exec_info,
            "run": folder.name,
            "case": name,
            "scenario": asdict(CASES[name]),
            "stop": "aborted",
            "rtp": {},
        }
        try:
            async with studio(folder, env, events) as (port, poll):
                info["stop"] = await call(
                    port, name, clips, events, folder, args, poll, info["rtp"]
                )
        except Exception as exc:
            # The raw server log is local. Never echo URLs or provider errors to the summary.
            code = exc.args[0] if type(exc) is RuntimeError and exc.args else None
            info.update(
                stop="error",
                error=code
                if code
                in {
                    "startup_failed",
                    "github_research_unavailable",
                    "server_exited",
                    "connection_lost",
                    "media_ended",
                }
                else type(exc).__name__,
            )
        finally:
            (folder / "events.jsonl").write_text(
                "".join(dump(asdict(e)) + "\n" for e in sorted(events, key=lambda e: e.ms)),
                encoding="utf-8",
            )
            (folder / "run.json").write_text(dump(info) + "\n", encoding="utf-8")
        row = {**info, **result_for(info, events)}
        with (root / "summary.jsonl").open("a", encoding="utf-8") as report:
            print(dump(row), file=report)
        print(row["status"], row["reason"], "window=", row["window"], flush=True)
        counts[row["status"]] += 1
        if row["status"] == "error":
            break
    print(dump(counts))
    return int(any(status != "pass" for status in counts))


def analyze(folder):
    """Recompute one case or a whole batch from the captured event timeline."""
    if (folder / "run.json").is_file():
        cases = [folder]
    else:
        cases = sorted(p for p in folder.glob("[0-9]*-*") if p.is_dir())
    if not cases:
        raise ValueError("empty batch")
    failed = False
    for case in cases:
        info = json.loads((case / "run.json").read_text(encoding="utf-8"))
        events = [
            Event(**json.loads(line))
            for line in (case / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        result = result_for(info, events)
        print(dump({"run": case.name, **result}))
        failed |= result["status"] != "pass"
    return int(failed)


def positive(raw):
    n = int(raw)
    if n < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Voice Studio 录音回放。真实通话会调用已配置的云服务。"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="列出场景")
    group.add_argument("--analyze", type=Path, metavar="DIR", help="离线复核单次回放或整批结果")
    group.add_argument("--case", choices=CASES, nargs="+", help="按顺序运行场景")
    parser.add_argument("--recordings", type=Path, help="本地 NN_*.wav 所在目录")
    parser.add_argument("--check", action="store_true", help="只校验所选录音，不调用服务")
    parser.add_argument("--mode", choices=["observe", "resume", "revise"], default="resume")
    parser.add_argument("--repeat", type=positive, default=1)
    parser.add_argument("--delay-ms", type=int, default=40, help="触发后补入的静音时长")
    parser.add_argument("--trigger-timeout", type=positive, default=90, help="等候插话事件的秒数")
    parser.add_argument(
        "--timeout", type=positive, default=300, help="最后一段录音结束后的观察秒数"
    )
    parser.add_argument("--settle", type=positive, default=4, help="通过前继续观察的秒数")
    parser.add_argument("--save-audio", action="store_true", help="本地保存接收的回复音频")
    args = parser.parse_args(argv)
    if args.list:
        for key, case in CASES.items():
            print(
                key,
                case.description,
                case.trigger or "-",
                f"{case.first:02d}" + (f"+{case.second:02d}" if case.second else ""),
            )
        return 0
    if args.analyze:
        try:
            return analyze(args.analyze)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            parser.error("请提供包含 run.json 和 events.jsonl 的有效回放目录或完整批次目录")
    if not args.recordings or args.delay_ms < 0:
        parser.error("请指定 --recordings，且 --delay-ms 不能为负数")
    try:
        clips = recordings(args.recordings, args.case)
        if args.check:
            print(
                "录音检查通过",
                ", ".join(f"{key:02d} {len(data) / 32000:.2f}s" for key, data in clips.items()),
            )
            return 0
        env = _environment(args.mode)
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        parser.error(str(exc))
    return asyncio.run(run(args, args.case, clips, env))


if __name__ == "__main__":
    raise SystemExit(main())
