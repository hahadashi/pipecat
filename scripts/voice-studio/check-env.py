"""Set up, check or launch the local Voice Studio from either platform's scripts."""

import argparse
import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
import webbrowser
from http.client import HTTPConnection, HTTPException
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "examples" / "voice" / "volcengine-cascade.py"
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / "env.example"
STUDIO_END = "# --- Voice Studio 配置结束 ---"
LOG = ROOT / "log" / "pipecat-volc-timing.log"
HOST = "127.0.0.1"
SETUP = "setup-windows.ps1" if os.name == "nt" else "setup-macos.sh"
BRAVE_SETUP = f"{SETUP} -BraveOnly" if os.name == "nt" else f"{SETUP} --brave-only"
REQUIRED = ("VOLCENGINE_VOICE_API_KEY", "VOLCENGINE_TTS_SPEAKER", "ARK_API_KEY")


def setup():
    """Install only the local voice example's extras, preserving existing settings."""
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve() or sys.prefix == sys.base_prefix:
        sys.exit(f"请通过 {SETUP} 安装到本仓库的 .venv。")
    if find_spec("pip") is None:
        subprocess.run([sys.executable, "-m", "ensurepip"], check=True)
    packages = [
        "-e",
        ".[runner,webrtc,mcp]",
        "websockets>=15",
        "python-dotenv>=1.2",
        "httpx>=0.27,<1",
        "truststore>=0.10",
    ]
    if os.name == "nt":
        packages.append("tzdata")
    subprocess.run([sys.executable, "-m", "pip", "install", *packages], cwd=ROOT, check=True)


def check_dependencies():
    """Check imports and the time zone used by the local MCP server."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    modules = (
        "dotenv",
        "pipecat",
        "pipecat_ai_prebuilt",
        "aiortc",
        "mcp",
        "uvicorn",
        "fastapi",
        "onnxruntime",
    )
    missing = [name for name in modules if find_spec(name) is None]
    if missing:
        sys.exit(f"缺少依赖 {', '.join(missing)}，请运行 {SETUP}。")
    try:
        ZoneInfo("Asia/Shanghai")
    except ZoneInfoNotFoundError:
        sys.exit(f"缺少时区数据，请运行 {SETUP}。")
    if os.name == "nt":
        try:
            import_module("onnxruntime")
        except (ImportError, OSError):
            sys.exit("无法加载 ONNX Runtime，请检查 Python 架构和 Microsoft Visual C++ 运行库。")


def read_environment():
    """Read credentials for the service without exporting .env to the browser."""
    from dotenv import dotenv_values

    env = {k: v for k, v in dotenv_values(ENV_FILE, encoding="utf-8-sig").items() if v is not None}
    env.update(os.environ)
    return env


def install_brave(env):
    """Install the pinned optional server without exposing service keys to npm."""
    from volcengine_brave import MCP_DIR, BraveConfigError, node_entrypoint, node_environment

    npm = shutil.which("npm")
    if not npm or not shutil.which("node"):
        raise BraveConfigError("node_or_npm_missing")
    try:
        result = subprocess.run(
            [npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund", "--prefer-offline"],
            cwd=MCP_DIR,
            env=node_environment(env, install=True),
            timeout=120,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        raise BraveConfigError("npm_timeout") from None
    except OSError:
        raise BraveConfigError("npm_unavailable") from None
    if result.returncode:
        # Raw npm diagnostics can include authenticated proxy URLs.
        raise BraveConfigError("npm_install_failed")
    node_entrypoint()
    print("Brave MCP 本地依赖已安装。")


def create_template():
    """Copy only Voice Studio's section, preserving comments and excluding unrelated examples."""
    if not ENV_EXAMPLE.is_file():
        sys.exit(f"请先恢复配置模板 {ENV_EXAMPLE}。")
    source = ENV_EXAMPLE.read_text(encoding="utf-8-sig")
    studio, marker, _ = source.partition(f"\n{STUDIO_END}\n")
    if not marker or not studio.strip():
        sys.exit(f"无法识别 {ENV_EXAMPLE} 中的 Voice Studio 配置，请检查结束标记 {STUDIO_END}。")
    with open(
        ENV_FILE, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as template:
        template.write(studio.rstrip("\n") + "\n")
    print(f"已创建配置文件 {ENV_FILE}，请填写语音和方舟密钥，并确认示例音色可用。")


def check_port(port):
    """Fail early when another service is already listening."""
    with socket.socket() as probe:
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            sys.exit(f"{HOST}:{port} 不可用，请检查端口占用或换一个端口。")


def studio_ready(port):
    """Probe the actual page directly, bypassing system HTTP proxies."""
    connection = HTTPConnection(HOST, port, timeout=1)
    try:
        connection.request("GET", "/studio")
        with connection.getresponse() as response:
            response.read()
            return response.status == 200
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def launch(env, port, open_browser):
    """Keep the service in the foreground until it exits or the user presses Ctrl+C."""
    url = f"http://{HOST}:{port}/studio"
    LOG.parent.mkdir(mode=0o700, exist_ok=True)
    command = [
        sys.executable,
        "-B",
        "-u",
        str(ENTRY),
        "-t",
        "webrtc",
        "--host",
        HOST,
        "--port",
        str(port),
    ]
    print(f"正在启动 {url}  按 Ctrl+C 停止\n服务日志 {LOG}", flush=True)
    with LOG.open("ab") as output:
        server = subprocess.Popen(
            command,
            cwd=ROOT,
            # The runner calls load_dotenv(override=True). Keep the validated shell overrides.
            env={
                **env,
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
                "PYTHON_DOTENV_DISABLED": "1",
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 90
        while not studio_ready(port):
            if server.poll() is not None:
                sys.exit(f"服务启动失败，请检查 {LOG}")
            if time.monotonic() >= deadline:
                sys.exit(f"等待工作台就绪超时，请检查 {LOG}")
            time.sleep(0.25)
        print(f"工作台已就绪 {url}", flush=True)
        if open_browser:
            try:
                opened = webbrowser.open(url)
            except (OSError, webbrowser.Error):
                opened = False
            if not opened:
                print("请手动打开上方地址。")
        return server.wait()
    except KeyboardInterrupt:
        # Ctrl+C also reaches the foreground server. Give it time to close its MCP clients.
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return 130
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main():
    """Run the selected action, defaulting to a read-only environment check."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--setup", action="store_true", help="Install dependencies into .venv")
    mode.add_argument("--start", action="store_true", help="Start the WebRTC service")
    install = parser.add_mutually_exclusive_group()
    install.add_argument(
        "--brave-only", action="store_true", help="Install or repair only Brave MCP"
    )
    install.add_argument("--python-only", action="store_true", help="Skip optional Node.js setup")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if (args.brave_only or args.python_only) and not args.setup:
        parser.error("--brave-only and --python-only require --setup")
    if not 1 <= args.port <= 65535:
        parser.error("端口范围为 1 到 65535")
    if sys.version_info < (3, 11):  # noqa: UP036 - bootstrap runs before installing the project
        sys.exit("需要 Python 3.11 或以上版本，推荐 Python 3.12。")

    # A python.org installation on macOS may have no CA bundle until certificates are set up.
    if sys.platform == "darwin" and not ssl.get_default_verify_paths().cafile:
        if Path("/etc/ssl/cert.pem").is_file():
            os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")
            os.environ.setdefault("PIP_CERT", os.environ["SSL_CERT_FILE"])

    sys.path.insert(0, str(ENTRY.parent))
    from volcengine_brave import BraveConfigError, node_entrypoint

    if args.setup and not args.brave_only:
        setup()
    if (args.setup or args.start) and not args.brave_only and not ENV_FILE.exists():
        create_template()
    if args.setup:
        if not args.python_only:
            env = read_environment()
            if args.brave_only or env.get("BRAVE_API_KEY", "").strip():
                try:
                    install_brave(env)
                except BraveConfigError as exc:
                    print(
                        f"Brave MCP 安装失败（{exc}）。请检查 Node.js、npm、代理和证书，再运行 {BRAVE_SETUP}。"
                    )
                    if args.brave_only:
                        return 1
        if not args.brave_only:
            print(f"Python 依赖已安装。请确认 {ENV_FILE} 已配置，再启动工作台。")
        return
    # Editable installs add src/ through a .pth file read on the next interpreter start.
    check_dependencies()
    env = read_environment()
    from volcengine_investigation_routing import empty_turn_recovery_mode

    try:
        recovery = empty_turn_recovery_mode(env)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"空话轮恢复模式为 {recovery}。")
    if env.get("VOLCENGINE_BACKEND_AGENT") == "1":
        from volcengine_investigation_routing import (
            investigation_capacity,
            investigation_queue_capacity,
            investigation_report_capacity,
            multi_start_enabled,
            multi_task_changes,
            task_confirmation_mode,
            task_snapshot_mode,
        )

        try:
            capacity = investigation_capacity(env)
            multi_task_changes(env)
            confirmation = task_confirmation_mode(env, capacity=capacity)
            snapshot = task_snapshot_mode(env)
            parallel = multi_start_enabled(env, capacity=capacity, confirmation=confirmation)
            queued = investigation_queue_capacity(env, parallel_starts=parallel)
            reports = investigation_report_capacity(env)
        except ValueError as exc:
            sys.exit(str(exc))
        print(f"每通电话的后台调查名额上限为 {capacity}，最多排队 {queued} 项。")
        print(f"前台任务快照模式为 {snapshot}。")
        if parallel:
            print(f"每通电话最多保留 {reports} 项尚未开播的调查，含执行中的预留。")
    if env.get("BRAVE_API_KEY", "").strip():
        try:
            node_entrypoint()
        except BraveConfigError as exc:
            print(f"Brave MCP 不可用（{exc}），请安装 Node.js 并运行 {BRAVE_SETUP}。")
            if (
                env.get("VOLCENGINE_BACKEND_AGENT") == "1"
                and env.get("VOLCENGINE_WEB_SEARCH_PROVIDER", "").strip().lower() == "api"
            ):
                print("后台网页调查已选择独立 API，不需要 Node.js。")
    if env.get("VOLCENGINE_BACKEND_AGENT") == "1" and not env.get("GITHUB_PERSONAL_ACCESS_TOKEN"):
        print("未配置 GITHUB_PERSONAL_ACCESS_TOKEN，后台 GitHub 调查不可用。")
    missing = [key for key in REQUIRED if not env.get(key, "").strip()]
    if missing:
        sys.exit(f"请在 {ENV_FILE} 填写 {', '.join(missing)} 后运行启动脚本。")
    check_port(args.port)
    if args.start:
        return launch(env, args.port, not args.no_browser)
    print("本地环境检查通过。")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except (OSError, UnicodeError) as exc:
        sys.exit(f"请检查目录权限和文件编码（UTF-8）。{exc}")
