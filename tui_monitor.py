"""Live auto-updating terminal TUI monitor for the cancer-errors pipeline.

Run in any terminal tab:
    .venv/bin/python tui_monitor.py

Use `--once` to print a single snapshot and exit.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

LOG_GLOB = Path.home() / ".gemini/antigravity-cli/brain"


def _latest_modal_log() -> tuple[str, list[str], str]:
    logs = sorted(
        LOG_GLOB.glob("*/.system_generated/tasks/task-*.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for log in logs[:6]:
        try:
            text = log.read_text(errors="ignore")
        except OSError:
            continue
        if "Modal cancer-errors pipeline" in text or "modal_app.py" in text:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            return log.name, lines[-8:], text
    return "none", [], ""


def _infer_stage3_pct(full_text: str) -> tuple[int, str]:
    if "Complete in" in full_text or "App completed" in full_text:
        return 100, "Complete!"
    if "[3e]" in full_text:
        return 90, "[3f] Exporting HTML/CSV & evidence bundle..."
    if "[3d]" in full_text:
        return 75, "[3e] 32-thread within-figure copy-move..."
    if "[3c]" in full_text:
        return 58, "[3d] 32-thread multi-region RANSAC..."
    if "[3b]" in full_text:
        return 45, "[3c] 4-variant FAISS shortlist + crowd filter..."
    if "[3a] Loaded" in full_text:
        return 40, "[3b] Zero-I/O exact SHA-256..."
    m = re.findall(r"\[3a\] Progress: (\d+)/(\d+) loaded", full_text)
    if m:
        cur, tot = int(m[-1][0]), max(1, int(m[-1][1]))
        pct = 15 + int(25 * cur / tot)
        return pct, f"[3a] Loading .npz caches ({cur:,}/{tot:,})..."
    if "[3a]" in full_text:
        return 15, "[3a] Loading .npz caches from Modal Volume..."
    if "[Stage 2] Done" in full_text:
        return 12, "Starting Stage 3 (32 vCPU / 64 GB)..."
    if "[Stage 2]" in full_text:
        return 8, "[Stage 2] Cache-hitting 8,321 images across 32 containers..."
    return 5, "Initializing Modal run..."


def _bar(pct: int, width: int = 16) -> str:
    filled = int(round(width * max(0, min(100, pct)) / 100))
    return f"[{'█' * filled}{'░' * (width - filled)}] {pct:3d}%"


def build_panel() -> Panel:
    now = datetime.now().strftime("%H:%M:%S")
    log_name, tail, full_text = _latest_modal_log()
    full_summary_path = Path("tier1-full-review/summary.json")
    has_full = full_summary_path.exists()
    if has_full:
        ms = json.loads(full_summary_path.read_text())
        s3_pct = 100
        s3_msg = (
            f"Done · {ms.get('candidates_total', 0)} hits "
            f"({ms.get('candidates_cross_paper', 0)} cross-paper, "
            f"{ms.get('candidates_copy_move', 0)} copy-move)"
        )
        overall = 96
    else:
        s3_pct, s3_msg = _infer_stage3_pct(full_text)
        overall = 80 + int(0.16 * s3_pct)

    head_path = Path("provenance/governance-trail/HEAD")
    head_sha = head_path.read_text().strip()[:16] if head_path.exists() else "pending"

    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column(style="green", no_wrap=True)
    table.add_column(style="white")

    table.add_row("OVERALL PIPELINE", _bar(overall), f"Updated {now}")
    table.add_row("✓ Phase 1 · Engine/Bench", _bar(100), "25/25 recall · 0 FP · 38/38 tests")
    table.add_row("✓ Phase 2 · Tier 1 OpenAlex", _bar(100), "2,704 PMCIDs · 100 PIs · 11 cancers")
    table.add_row("✓ Phase 3 · 500-Paper Run", _bar(100), "1,972 figs -> 213 hits · Handmer HTML ready")
    table.add_row("✓ Paperclip Full-Text CLI", _bar(100), "Live (33ms line-pinned disclosure checks)")
    table.add_row(
        f"{'✓' if has_full else '◐'} Phase 4 · 2,704-Paper Modal",
        _bar(s3_pct),
        f"8,321 figs · {s3_msg}",
    )
    table.add_row("○ Final Triage & Deploy", _bar(0), "GitHub Pages + Railway (after Phase 4)")
    table.add_row("Provenance Trail HEAD", "", f"sha256:{head_sha}... (log: {log_name})")

    if tail:
        last_line = re.sub(r"\s+", " ", tail[-1])[:78]
        table.add_row("Live Modal Tail", "", f"[dim]{last_line}[/dim]")

    return Panel(
        table,
        title="[bold]CANCER-ERRORS · LIVE TUI MONITOR[/bold]",
        border_style="teal" if has_full else "cyan",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    console = Console()
    if args.once:
        console.print(build_panel())
        return
    with Live(build_panel(), console=console, refresh_per_second=1) as live:
        while True:
            time.sleep(args.interval)
            live.update(build_panel())


if __name__ == "__main__":
    main()
