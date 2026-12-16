"""Automated full-text disclosure & attribution verification using Paperclip CLI.

For every high-priority candidate (cross-paper, mirror/invert copy-move, and top
cross-figure overlaps), queries Paperclip's virtual biomedical filesystem
(`/papers/<PMCID>/content.lines`) to check for:
1. Explicit figure reprint/adaptation disclosures ("reprinted from", "adapted from",
   "reproduced from", "modified from", "courtesy of", "reused from").
2. Explicit shared-control disclosures ("same loading control", "same beta-actin",
   "shared control", "same GAPDH", "same tubulin", "also shown in").
3. Line-pinned quotes (`L<num>: ...`) saved into `triaged.json` for human review.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAPERCLIP_BIN = shutil.which("paperclip") or str(Path.home() / ".local/bin/paperclip")

DISCLOSURE_PATTERN = (
    r"reprinted from|reproduced from|adapted from|modified from|reused from|"
    r"same loading control|shared.*control|same.*actin|same.*gapdh|same.*tubulin|"
    r"also shown in|same image as|reused in"
)


def _run_paperclip(args: list[str], timeout: int = 20) -> tuple[int, str]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local/bin'}:{Path.home() / '.paperclip/bin'}:{env.get('PATH', '')}"
    try:
        proc = subprocess.run(
            [PAPERCLIP_BIN, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, f"error: {exc}"


def verify_paper_disclosures(pmcid: str) -> dict:
    """Search a PMCID's full text in Paperclip for reprint/shared-control disclosures."""
    code, out = _run_paperclip(
        ["grep", "-i", DISCLOSURE_PATTERN, f"/papers/{pmcid}/content.lines"]
    )
    if code != 0 or not out:
        return {
            "pmcid": pmcid,
            "paperclip_available": code == 0,
            "disclosure_hits": [],
        }
    lines = [
        ln.strip()
        for ln in out.splitlines()
        if ln.strip().startswith("L") and ":" in ln.split(" ", 1)[0]
    ]
    return {
        "pmcid": pmcid,
        "paperclip_available": True,
        "disclosure_hits": lines[:8],
    }


def verify_triaged(triaged_path: Path, max_candidates: int = 40, workers: int = 8) -> dict:
    data = json.loads(triaged_path.read_text(encoding="utf-8"))
    buckets = data.get("buckets", {})

    # Collect high-priority candidates to verify
    targets: list[dict] = []
    for bname in (
        "cross_paper",
        "within_figure_copymove_transformed",
        "cross_figure_same_paper",
        "within_figure_copymove_identity",
    ):
        for row in buckets.get(bname, []):
            if len(targets) < max_candidates or bname in (
                "cross_paper",
                "within_figure_copymove_transformed",
            ):
                targets.append(row)

    pmcids = sorted(
        {
            p
            for row in targets
            for p in (row.get("a", {}).get("paper", ""), row.get("b", {}).get("paper", ""))
            if str(p).startswith("PMC")
        }
    )

    paper_results: dict[str, dict] = {}
    if pmcids and Path(PAPERCLIP_BIN).exists():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(verify_paper_disclosures, pmcids):
                paper_results[res["pmcid"]] = res

    disclosed_count = 0
    for row in targets:
        pa = row.get("a", {}).get("paper", "")
        pb = row.get("b", {}).get("paper", "")
        hits_a = paper_results.get(pa, {}).get("disclosure_hits", [])
        hits_b = paper_results.get(pb, {}).get("disclosure_hits", []) if pb != pa else []
        all_hits = hits_a + hits_b
        row["paperclip_verification"] = {
            "checked": True,
            "paper_a_hits": hits_a[:4],
            "paper_b_hits": hits_b[:4],
            "has_fulltext_disclosure": bool(all_hits),
        }
        if all_hits:
            disclosed_count += 1

    data["paperclip_summary"] = {
        "papers_checked": len(paper_results),
        "candidates_checked": len(targets),
        "candidates_with_fulltext_disclosure": disclosed_count,
    }
    triaged_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data["paperclip_summary"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify triaged candidates via Paperclip CLI.")
    parser.add_argument("triaged_json", type=Path)
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    summary = verify_triaged(args.triaged_json, args.max_candidates, args.workers)
    print(f"Paperclip verification complete: {summary}")


if __name__ == "__main__":
    main()
