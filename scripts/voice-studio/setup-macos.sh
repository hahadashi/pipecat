#!/usr/bin/env bash
# Usage: ./setup-macos.sh [--brave-only | --python-only]
set -euo pipefail
umask 077

here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
if [[ ! -x .venv/bin/python ]]; then
    if [[ "${1:-}" == --brave-only ]]; then
        echo 'Run setup-macos.sh first to create the Python environment.' >&2
        exit 1
    fi
    python="${PYTHON:-python3.12}"
    if ! command -v "$python" >/dev/null; then
        echo 'Install Python 3.12 or set PYTHON to a compatible Python executable.' >&2
        exit 1
    fi
    "$python" -m venv .venv
fi
exec .venv/bin/python -B -X utf8 "$here/check-env.py" --setup "$@"
