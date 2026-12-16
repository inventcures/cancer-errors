"""Automated candidate triage and classification for cancer-errors review bundles.

Reads ``<review_dir>/matches.json`` and ``<review_dir>/summary.json``, classifies
each candidate into structured scientific triage buckets, ranks high-signal
candidates for human review, and writes ``<review_dir>/triaged.json``.

Buckets:
  - ``cross_paper``: matches between two different PMCIDs (highest priority;
    automatically checks captions/titles for explicit reprint/adaptation
    attribution or review-article context).
  - ``within_figure_copymove_transformed``: ``RootSIFT-copymove`` with a
    non-identity geometric/intensity transform (``mirror``, ``invert``,
    ``mirror-invert``) — very high signal.
  - ``cross_figure_same_paper``: matches between two different figures in the
    same paper (excluding publisher duplicates).
  - ``within_figure_copymove_identity``: ``RootSIFT-copymove`` with an
    ``identity`` transform (sorted by inliers & citations).
  - ``publisher_duplicate``: same-paper publisher color/B&W/layout variants
    (e.g. ``_OC`` vs ``_PB``), ``exact-sha256`` identical files within the same
    paper, or graphical abstract/scheme files (``fx1``, ``ga1``, ``sc1``)
    duplicating a main figure.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

BUCKET_ORDER = (
    "cross_paper",
    "within_figure_copymove_transformed",
    "cross_figure_same_paper",
    "within_figure_copymove_identity",
    "publisher_duplicate",
)

PUBLISHER_VARIANT_SUFFIX_RE = re.compile(
    r"_(?:OC|PB|BW|COL|COLOR|RGB|CMYK|HR|LR|WEB|PRINT|THUMB|HTML|ESM)$",
    re.IGNORECASE,
)

GRAPHICAL_ABSTRACT_STEM_RE = re.compile(
    r"^(?:fx\d+|ga\d+|sc\d+|abs\d*|graphical[_-]?abstract|toc)$",
    re.IGNORECASE,
)

ATTRIBUTION_RE = re.compile(
    r"\b(?:reprinted|adapted|reproduced|modified|taken|redrawn|derived)\s+"
    r"(?:from|with\s+permission(?:\s+from)?|after)\b(?:\s*\[?\d+\]?)?|"
    r"\bwith\s+permission\s+(?:from|of)\b|"
    r"\bcourtesy\s+of\b",
    re.IGNORECASE,
)

REVIEW_TITLE_RE = re.compile(
    r"\b(?:review|current\s+therapy|challenges\s+and\s+future|future\s+approaches|"
    r"overview|recent\s+advances|advances\s+in|update\s+on|state\s+of\s+the\s+art|"
    r"perspectives?\s+on|landscape\s+of)\b",
    re.IGNORECASE,
)

SUPP_FIGURE_RE = re.compile(
    r"(?:figsupp|supp|_s\d+|_esm\b|supplement)",
    re.IGNORECASE,
)


def _stem(file_path: str) -> str:
    return Path(str(file_path or "")).stem


def _filename(file_path: str) -> str:
    return Path(str(file_path or "")).name


def _normalize_publisher_stem(stem: str) -> str:
    """Strip trailing publisher color/print/web variant tokens (e.g. _OC, _PB)."""
    prev = None
    cur = stem
    while cur != prev:
        prev = cur
        cur = PUBLISHER_VARIANT_SUFFIX_RE.sub("", cur)
    return cur.lower()


def _is_graphical_abstract(stem: str) -> bool:
    return bool(GRAPHICAL_ABSTRACT_STEM_RE.match(stem))


def _check_attribution_and_review(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, list[str], bool]:
    """Detect explicit reprint/adaptation attribution or review-article titles."""
    evidence: list[str] = []
    for side_label, rec in (("A", a), ("B", b)):
        caption = str(rec.get("caption") or "")
        for m in ATTRIBUTION_RE.finditer(caption):
            start = max(0, m.start() - 25)
            end = min(len(caption), m.end() + 45)
            snippet = " ".join(caption[start:end].split())
            evidence.append(f"Panel {side_label} caption: \"{snippet}\"")
            break
    review_detected = False
    for rec in (a, b):
        title = str(rec.get("title") or "")
        if REVIEW_TITLE_RE.search(title):
            review_detected = True
    return bool(evidence), evidence, review_detected


def _max_citations(a: dict[str, Any], b: dict[str, Any]) -> int:
    vals = []
    for rec in (a, b):
        for k in ("cited_by_count", "crossref_cited_by_count"):
            v = rec.get(k)
            if isinstance(v, (int, float)):
                vals.append(int(v))
    return max(vals) if vals else 0


def _has_risk_signal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    for rec in (a, b):
        if (
            rec.get("retracted")
            or rec.get("has_retraction")
            or rec.get("has_correction")
            or rec.get("has_expression_of_concern")
        ):
            return True
    return False


def classify_candidate(row: dict[str, Any], index: int, evidence_dir: Path | None = None) -> dict[str, Any]:
    """Classify a single match record from ``matches.json`` into a triage bucket."""
    a = row.get("a") or {}
    b = row.get("b") or {}
    paper_a = str(a.get("paper") or "")
    paper_b = str(b.get("paper") or "")
    method = str(row.get("method") or "")
    variant = row.get("variant")
    variant_norm = str(variant or "identity").lower()
    inliers = int(row.get("inliers") or 0)
    score = float(row.get("score") or 0.0)

    file_a = str(a.get("file") or "")
    file_b = str(b.get("file") or "")
    stem_a = _stem(file_a)
    stem_b = _stem(file_b)

    attribution_detected = False
    attribution_evidence: list[str] = []
    review_article_detected = False
    bucket_reason = ""
    triage_note = ""

    if paper_a and paper_b and paper_a != paper_b:
        bucket = "cross_paper"
        attribution_detected, attribution_evidence, review_article_detected = (
            _check_attribution_and_review(a, b)
        )
        if attribution_detected:
            bucket_reason = "cross_paper_attributed_reprint"
            triage_note = (
                "Cross-paper match with explicit attribution text detected in caption; "
                "verify reprint permission and citation."
            )
        elif review_article_detected:
            bucket_reason = "cross_paper_review_context"
            triage_note = (
                "Cross-paper match involving a likely review article; "
                "check original paper and legend for attribution."
            )
        else:
            bucket_reason = "cross_paper_unattributed"
            triage_note = (
                "Unattributed cross-paper figure overlap; highest priority for human verification."
            )
    elif method == "RootSIFT-copymove":
        if variant_norm in ("mirror", "invert", "mirror-invert"):
            bucket = "within_figure_copymove_transformed"
            bucket_reason = f"copymove_{variant_norm}"
            triage_note = (
                f"Within-figure copy-move with non-identity transform ({variant_norm}); "
                "high-priority screening signal."
            )
        else:
            bucket = "within_figure_copymove_identity"
            bucket_reason = "copymove_identity"
            triage_note = (
                "Within-figure identity copy-move; verify whether panels represent distinct conditions or intentional zoom/control reuse."
            )
    else:
        # Same paper, non-copymove: check publisher duplicate rules first.
        norm_a = _normalize_publisher_stem(stem_a)
        norm_b = _normalize_publisher_stem(stem_b)
        if method == "exact-sha256":
            bucket = "publisher_duplicate"
            bucket_reason = "exact_sha256_same_paper"
            triage_note = "Byte-identical image file duplicated within the same paper package."
        elif stem_a != stem_b and norm_a and norm_a == norm_b:
            bucket = "publisher_duplicate"
            bucket_reason = "publisher_color_or_layout_variant"
            triage_note = (
                f"Same figure stem ({norm_a}) with publisher color/print/layout variant suffixes "
                f"({stem_a} vs {stem_b})."
            )
        elif _is_graphical_abstract(stem_a) or _is_graphical_abstract(stem_b):
            bucket = "publisher_duplicate"
            bucket_reason = "graphical_abstract_duplicate"
            triage_note = (
                f"Graphical abstract or scheme asset ({stem_a} vs {stem_b}) reusing a main figure panel."
            )
        else:
            bucket = "cross_figure_same_paper"
            if variant_norm in ("mirror", "invert", "mirror-invert"):
                bucket_reason = f"same_paper_cross_figure_{variant_norm}"
                triage_note = (
                    f"Same-paper cross-figure overlap with {variant_norm} transform; verify distinct experimental conditions."
                )
            elif SUPP_FIGURE_RE.search(stem_a) or SUPP_FIGURE_RE.search(stem_b):
                bucket_reason = "same_paper_supp_figure_overlap"
                triage_note = (
                    "Overlap between main and supplementary figure in the same paper; verify whether disclosed as shared control/overview."
                )
            else:
                bucket_reason = "same_paper_cross_figure"
                triage_note = (
                    "Overlap between two distinct figures in the same paper; check legends for shared controls or accidental reuse."
                )

    has_evidence = False
    if evidence_dir is not None:
        has_evidence = (
            (evidence_dir / f"{index}-a.png").exists()
            and (evidence_dir / f"{index}-b.png").exists()
        )

    enriched = dict(row)
    enriched.update(
        {
            "evidence_index": index,
            "bucket": bucket,
            "bucket_reason": bucket_reason,
            "triage_note": triage_note,
            "attribution_detected": attribution_detected,
            "attribution_evidence": attribution_evidence,
            "review_article_detected": review_article_detected,
            "max_citations": _max_citations(a, b),
            "has_risk_signal": _has_risk_signal(a, b),
            "is_transformed": variant_norm in ("mirror", "invert", "mirror-invert"),
            "variant_normalized": variant_norm,
            "inliers_count": inliers,
            "score_float": score,
            "file_a_name": _filename(file_a),
            "file_b_name": _filename(file_b),
            "has_evidence_images": has_evidence,
        }
    )
    return enriched


def _sort_key_for_bucket(bucket: str, item: dict[str, Any]) -> tuple:
    inliers = item.get("inliers_count", 0)
    cites = item.get("max_citations", 0)
    score = item.get("score_float", 0.0)
    risk = 1 if item.get("has_risk_signal") else 0
    transformed = 1 if item.get("is_transformed") else 0
    if bucket == "cross_paper":
        unattributed = 0 if item.get("attribution_detected") else 1
        return (unattributed, risk, inliers, cites, score)
    if bucket == "within_figure_copymove_transformed":
        return (risk, inliers, cites, score)
    if bucket == "cross_figure_same_paper":
        return (transformed, risk, inliers, cites, score)
    if bucket == "within_figure_copymove_identity":
        return (risk, inliers, cites, score)
    return (inliers, score)


def triage_review_dir(review_dir: Path) -> dict[str, Any]:
    """Triage all candidates in ``review_dir`` and write ``triaged.json``."""
    review_dir = Path(review_dir)
    matches_path = review_dir / "matches.json"
    summary_path = review_dir / "summary.json"
    evidence_dir = review_dir / "evidence"

    matches = json.loads(matches_path.read_text(encoding="utf8"))
    summary = (
        json.loads(summary_path.read_text(encoding="utf8"))
        if summary_path.exists()
        else {}
    )

    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in BUCKET_ORDER}
    for idx, row in enumerate(matches, 1):
        item = classify_candidate(row, idx, evidence_dir=evidence_dir)
        buckets[item["bucket"]].append(item)

    for b in BUCKET_ORDER:
        buckets[b].sort(key=lambda x: _sort_key_for_bucket(b, x), reverse=True)

    counts = {b: len(buckets[b]) for b in BUCKET_ORDER}
    counts["total"] = len(matches)
    counts["actionable_total"] = len(matches) - counts["publisher_duplicate"]
    counts["cross_paper_attributed"] = sum(
        1 for x in buckets["cross_paper"] if x.get("attribution_detected")
    )
    counts["cross_paper_unattributed"] = (
        counts["cross_paper"] - counts["cross_paper_attributed"]
    )

    priority_candidates = [
        *buckets["cross_paper"],
        *buckets["within_figure_copymove_transformed"],
        *buckets["cross_figure_same_paper"],
        *buckets["within_figure_copymove_identity"],
    ]

    result = {
        "review_dir": str(review_dir),
        "summary": summary,
        "counts": counts,
        "buckets": buckets,
        "priority_candidates": priority_candidates,
    }

    out_path = review_dir / "triaged.json"
    out_path.write_text(
        json.dumps(result, indent=2, default=str),
        encoding="utf8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Triage and classify figure-audit candidates in a review folder."
    )
    parser.add_argument(
        "review_dir_pos",
        nargs="?",
        help="Path to review directory containing matches.json and summary.json.",
    )
    parser.add_argument(
        "--review-dir",
        dest="review_dir_opt",
        help="Path to review directory containing matches.json and summary.json.",
    )
    args = parser.parse_args(argv)
    target = args.review_dir_opt or args.review_dir_pos or "tier1-500-review"
    result = triage_review_dir(Path(target))
    c = result["counts"]
    print(f"Triaged {c['total']} candidates in {target} -> {Path(target) / 'triaged.json'}")
    for b in BUCKET_ORDER:
        print(f"  {b:36s}: {c[b]}")
    print(f"  {'actionable_total':36s}: {c['actionable_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
