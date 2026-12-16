#!/usr/bin/env bash
# Usage: ./start-macos.sh [--port 7860] [--no-browser]
set -euo pipefail
umask 077

here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
if [[ ! -x .venv/bin/python ]]; then
    "$here/setup-macos.sh" --python-only
fi
exec .venv/bin/python -B -X utf8 "$here/check-env.py" --start "$@"
