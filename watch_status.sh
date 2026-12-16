#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec watch -n 2 -c .venv/bin/python tui_monitor.py --once
