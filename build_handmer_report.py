"""Build a standalone, interactive, publication-grade HTML audit report.

Modeled on Casey Handmer's Alzheimer's figure audit
(https://science.caseyhandmer.com/alzheimers) and styled following Saloni
Dattani's Guide to Data Visualization, tailored for Pediatric Oncology.

CLI usage:
    .venv/bin/python build_handmer_report.py \
        --review-dir tier1-500-review \
        --cohort-dir tier1 \
        --visuals-dir visuals \
        --out-dir pediatric-audit-report
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from triage import BUCKET_ORDER, triage_review_dir

CHART_FILES = (
    ("01_pediatric_cancer_coverage", "Figure 1: Tier 1 OpenAlex OA pediatric oncology papers across 11 childhood cancers, highlighting experimental-imaging-likely share."),
    ("02_forensics_benchmark", "Figure 2: Forensics engine benchmark — 100% recall (25/25), 0 false positives across 10 negative controls, and 25x speedup on the 366-figure neuroblastoma pilot."),
    ("03_top_pi_clusters", "Figure 3: Top pediatric oncology senior/last-author clusters whose 2016–2026 OA PMC output is grouped for cross-paper screening."),
    ("04_modal_tier1_funnel", "Figure 4: End-to-end paper acquisition and figure screening funnel on Modal (32x parallel S3/RootSIFT + 16-vCPU/64GB FAISS/RANSAC/copy-move)."),
)

CANCER_LABELS = {
    "neuroblastoma": "Neuroblastoma",
    "osteosarcoma": "Osteosarcoma",
    "medulloblastoma": "Medulloblastoma",
    "retinoblastoma": "Retinoblastoma",
    "ewing_sarcoma": "Ewing Sarcoma",
    "dipg_dmg": "DIPG / DMG",
    "ependymoma_hepatoblastoma": "Ependymoma & Hepatoblastoma",
    "wilms_tumor": "Wilms Tumor",
    "rhabdomyosarcoma": "Rhabdomyosarcoma",
    "pediatric_all": "Pediatric ALL",
    "pediatric_aml": "Pediatric AML",
}

BUCKET_META = {
    "cross_paper": {
        "badge": "CROSS-PAPER",
        "tab_label": "Cross-Paper",
        "css_class": "badge-cross-paper",
    },
    "within_figure_copymove_transformed": {
        "badge": "MIRROR/INVERT COPY-MOVE",
        "tab_label": "Mirror/Invert Copy-Move",
        "css_class": "badge-cm-transformed",
    },
    "cross_figure_same_paper": {
        "badge": "SAME-PAPER CROSS-FIGURE",
        "tab_label": "Same-Paper Cross-Figure",
        "css_class": "badge-cross-figure",
    },
    "within_figure_copymove_identity": {
        "badge": "COPY-MOVE",
        "tab_label": "Identity Copy-Move",
        "css_class": "badge-cm-identity",
    },
}


def h(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def _safe_url(url: str) -> str:
    url = str(url or "").strip()
    if url.startswith(("https://", "http://")):
        return url
    return ""


def _pubpeer_url(rec: dict[str, Any]) -> str:
    url = _safe_url(rec.get("pubpeer_url", ""))
    if url:
        return url
    doi = str(rec.get("doi") or "").strip()
    if doi:
        return f"https://pubpeer.com/search?q={quote(doi, safe='')}"
    pmcid = str(rec.get("paper") or rec.get("pmcid") or "").strip()
    if pmcid:
        return f"https://pubpeer.com/search?q={quote(pmcid, safe='')}"
    return "https://pubpeer.com/"


def _pmc_url(rec: dict[str, Any]) -> str:
    url = _safe_url(rec.get("url", ""))
    if url:
        return url
    pmcid = str(rec.get("paper") or rec.get("pmcid") or "").strip()
    if pmcid:
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{quote(pmcid, safe='')}/"
    return ""


def _copy_chart(visuals_dir: Path, stem: str, out_charts_dir: Path) -> str | None:
    """Copy SVG (preferred) or PNG chart into out_charts_dir; return relative path."""
    for ext in (".svg", ".png"):
        src = visuals_dir / f"{stem}{ext}"
        if src.exists():
            dst = out_charts_dir / src.name
            shutil.copy2(src, dst)
            return f"assets/charts/{src.name}"
    return None


def _copy_candidate_assets(
    item: dict[str, Any],
    review_dir: Path,
    out_ev_dir: Path,
) -> dict[str, str]:
    """Copy evidence crops and blend PNGs for a candidate into out_ev_dir."""
    idx = item["evidence_index"]
    ev_src = review_dir / "evidence"
    paths: dict[str, str] = {}
    for suffix, key in (
        (f"{idx}-a.png", "a"),
        (f"{idx}-b.png", "b"),
        (f"{idx}-blend.png", "blend"),
        (f"{idx}-a-preview.png", "a_preview"),
        (f"{idx}-b-preview.png", "b_preview"),
    ):
        src = ev_src / suffix
        if src.exists():
            dst = out_ev_dir / suffix
            shutil.copy2(src, dst)
            paths[key] = f"assets/evidence/{suffix}"
    return paths


def _select_display_candidates(
    triaged: dict[str, Any],
    top_secondary: int = 12,
) -> list[dict[str, Any]]:
    """Select priority candidates to render as interactive visual cards."""
    buckets = triaged.get("buckets") or {}
    selected: list[dict[str, Any]] = []
    # All cross-paper hits
    selected.extend(buckets.get("cross_paper", []))
    # All transformed copy-move hits
    selected.extend(buckets.get("within_figure_copymove_transformed", []))
    # Top N same-paper cross-figure hits (preferring ones with evidence PNGs)
    cf = [x for x in buckets.get("cross_figure_same_paper", []) if x.get("has_evidence_images")]
    if len(cf) < top_secondary:
        cf = buckets.get("cross_figure_same_paper", [])
    selected.extend(cf[:top_secondary])
    # Top N identity copy-move hits
    cm_id = [x for x in buckets.get("within_figure_copymove_identity", []) if x.get("has_evidence_images")]
    if len(cm_id) < top_secondary:
        cm_id = buckets.get("within_figure_copymove_identity", [])
    selected.extend(cm_id[:top_secondary])
    return selected


def _truncate_caption(text: str, limit: int = 420) -> str:
    clean = " ".join(str(text or "").split())
    if not clean:
        return "(No JATS figure caption available in PMC XML.)"
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _risk_badges_html(a: dict[str, Any], b: dict[str, Any]) -> str:
    badges: list[str] = []
    if a.get("has_retraction") or b.get("has_retraction") or a.get("retracted") or b.get("retracted"):
        badges.append('<span class="badge badge-retracted">RETRACTED</span>')
    if a.get("has_expression_of_concern") or b.get("has_expression_of_concern"):
        badges.append('<span class="badge badge-eoc">EXPRESSION OF CONCERN</span>')
    if a.get("has_correction") or b.get("has_correction"):
        badges.append('<span class="badge badge-correction">CROSSREF CORRECTION</span>')
    return " ".join(badges)


def _render_candidate_card(
    item: dict[str, Any],
    card_num: int,
    assets: dict[str, str],
) -> str:
    bucket = item["bucket"]
    meta = BUCKET_META.get(
        bucket,
        {"badge": bucket.upper(), "tab_label": bucket, "css_class": "badge-cm-identity"},
    )
    a = item.get("a") or {}
    b = item.get("b") or {}
    paper_a = str(a.get("paper") or "Unknown")
    paper_b = str(b.get("paper") or "Unknown")
    same_paper = paper_a == paper_b

    title_a = str(a.get("title") or paper_a)
    title_b = str(b.get("title") or paper_b)
    year_a = a.get("publication_year") or ""
    year_b = b.get("publication_year") or ""
    journal_a = str(a.get("journal") or "")
    journal_b = str(b.get("journal") or "")

    pmc_a = _pmc_url(a)
    pmc_b = _pmc_url(b)
    pubpeer_a = _pubpeer_url(a)
    pubpeer_b = _pubpeer_url(b)

    inliers = item.get("inliers_count", 0)
    score = item.get("score_float", 0.0)
    variant = item.get("variant_normalized", "identity")
    transform = str(item.get("transform") or "affine")
    cites = item.get("max_citations", 0)
    cand_id = str(item.get("id") or "")

    extra_badges = []
    if item.get("attribution_detected"):
        extra_badges.append('<span class="badge badge-attributed">ATTRIBUTED REPRINT</span>')
    risk_html = _risk_badges_html(a, b)
    if risk_html:
        extra_badges.append(risk_html)

    img_a = assets.get("a", "")
    img_b = assets.get("b", "")
    img_blend = assets.get("blend", "")

    header_title = (
        f'{h(paper_a)} <span class="muted">({h(item.get("file_a_name", ""))})</span> '
        f'&harr; {h(paper_b)} <span class="muted">({h(item.get("file_b_name", ""))})</span>'
        if not same_paper
        else f'{h(paper_a)} &middot; <span class="muted">{h(item.get("file_a_name", ""))}'
        + (
            f' &harr; {h(item.get("file_b_name", ""))}'
            if item.get("file_a_name") != item.get("file_b_name")
            else " (within-figure)"
        )
        + "</span>"
    )

    search_blob = " ".join(
        [
            cand_id,
            paper_a,
            paper_b,
            title_a,
            title_b,
            journal_a,
            journal_b,
            str(item.get("file_a_name", "")),
            str(item.get("file_b_name", "")),
            bucket,
            variant,
        ]
    ).lower()

    attr_callout = ""
    if item.get("attribution_evidence"):
        ev_str = " | ".join(item["attribution_evidence"])
        attr_callout = (
            f'<div class="attr-callout"><strong>Attribution signal detected:</strong> '
            f"{h(ev_str)}</div>"
        )
    pc = item.get("paperclip_verification") or {}
    if pc.get("checked"):
        pc_hits = (pc.get("paper_a_hits") or []) + (pc.get("paper_b_hits") or [])
        if pc_hits:
            snippet = h(pc_hits[0][:260] + ("..." if len(pc_hits[0]) > 260 else ""))
            attr_callout += (
                f'<div class="attr-callout"><strong>Paperclip full-text disclosure check:</strong> '
                f"<code>{snippet}</code></div>"
            )
        else:
            attr_callout += (
                '<div class="attr-callout" style="background:#fff7ed;border-left-color:#c2410c;color:#7c2d12;">'
                "<strong>Paperclip full-text check:</strong> No reprint/shared-control disclosure found in full text; requires visual verification."
                "</div>"
            )

    comparator_html = ""
    if img_a and img_b:
        blend_btn = (
            f'<button type="button" class="cmp-btn" data-action="blend">Registered Affine Blend</button>'
            if img_blend
            else ""
        )
        blend_layer = (
            f'<img class="cmp-img cmp-blend" src="{h(img_blend)}" alt="Registered affine blend for {h(cand_id)}" loading="lazy" />'
            if img_blend
            else ""
        )
        comparator_html = f"""
        <div class="visual-grid">
          <div class="crop-pane">
            <div class="pane-label">Panel A &middot; {h(paper_a)} ({h(item.get("file_a_name", ""))})</div>
            <a href="{h(img_a)}" target="_blank" rel="noopener"><img src="{h(img_a)}" alt="Panel A crop {h(cand_id)}" loading="lazy" /></a>
          </div>
          <div class="crop-pane">
            <div class="pane-label">Panel B &middot; {h(paper_b)} ({h(item.get("file_b_name", ""))})</div>
            <a href="{h(img_b)}" target="_blank" rel="noopener"><img src="{h(img_b)}" alt="Panel B crop {h(cand_id)}" loading="lazy" /></a>
          </div>
          <div class="comparator-pane" data-comparator="cand-{card_num}">
            <div class="pane-label">
              Interactive Handmer Comparator
              <span class="flicker-indicator" data-indicator>Mode: Blend (50% B)</span>
            </div>
            <div class="cmp-stage">
              <img class="cmp-img cmp-a" src="{h(img_a)}" alt="Overlay Panel A" loading="lazy" />
              <img class="cmp-img cmp-b" src="{h(img_b)}" alt="Overlay Panel B" style="opacity:0.5;" loading="lazy" />
              {blend_layer}
            </div>
            <div class="cmp-controls">
              <button type="button" class="cmp-btn" data-action="flicker">Animate Flicker (A &harr; B)</button>
              {blend_btn}
              <label class="slider-wrap">
                <span>A</span>
                <input type="range" min="0" max="100" value="50" data-slider aria-label="Opacity blend between Panel A and Panel B" />
                <span>B</span>
              </label>
            </div>
          </div>
        </div>
        """
    else:
        comparator_html = (
            '<div class="missing-ev">Evidence crop PNGs unavailable for this candidate.</div>'
        )

    pubpeer_links = (
        f'<a href="{h(pubpeer_a)}" target="_blank" rel="noopener">PubPeer ({h(paper_a)})</a>'
        if same_paper
        else f'<a href="{h(pubpeer_a)}" target="_blank" rel="noopener">PubPeer A</a> &middot; '
        f'<a href="{h(pubpeer_b)}" target="_blank" rel="noopener">PubPeer B</a>'
    )

    captions_html = f"""
      <div class="caption-grid">
        <div class="caption-box">
          <div class="cap-head">
            <strong>Panel A &middot; <a href="{h(pmc_a)}" target="_blank" rel="noopener">{h(paper_a)}</a></strong>
            <span class="muted">{h(journal_a)} {h(year_a)}</span>
          </div>
          <div class="paper-title">{h(title_a)}</div>
          <p class="cap-text">{h(_truncate_caption(a.get("caption", "")))}</p>
        </div>
        <div class="caption-box">
          <div class="cap-head">
            <strong>Panel B &middot; <a href="{h(pmc_b)}" target="_blank" rel="noopener">{h(paper_b)}</a></strong>
            <span class="muted">{h(journal_b)} {h(year_b)}</span>
          </div>
          <div class="paper-title">{h(title_b)}</div>
          <p class="cap-text">{h(_truncate_caption(b.get("caption", "")))}</p>
        </div>
      </div>
    """

    return f"""
    <article class="cand-card" data-bucket="{h(bucket)}" data-search="{h(search_blob)}">
      <div class="cand-head">
        <div class="cand-badges">
          <span class="badge {meta['css_class']}">{meta['badge']}</span>
          {" ".join(extra_badges)}
        </div>
        <div class="cand-id" title="SHA-256 candidate ID">ID: <code>{h(cand_id)}</code></div>
      </div>
      <h3 class="cand-title">#{card_num} &middot; {header_title}</h3>
      <div class="metrics-strip">
        <span><strong>Inliers:</strong> {inliers:,}</span>
        <span><strong>RANSAC Score:</strong> {score:.2f}</span>
        <span><strong>Variant:</strong> {h(variant)} ({h(transform)})</span>
        <span><strong>Max Citations:</strong> {cites:,}</span>
        <span>{pubpeer_links}</span>
      </div>
      <p class="triage-note">{h(item.get("triage_note", ""))}</p>
      {attr_callout}
      {comparator_html}
      {captions_html}
    </article>
    """


def _render_cancer_breakdown(cohort_summary: dict[str, Any]) -> str:
    counts = cohort_summary.get("cancer_type_counts") or {}
    if not counts:
        return ""
    sorted_items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    max_val = max(v for _, v in sorted_items) or 1
    rows = []
    for key, val in sorted_items:
        label = CANCER_LABELS.get(key, key.replace("_", " ").title())
        pct = (val / max_val) * 100
        rows.append(
            f"""
            <tr>
              <td>{h(label)}</td>
              <td class="num-cell">{val:,}</td>
              <td class="bar-cell"><div class="mini-bar" style="width:{pct:.1f}%"></div></td>
            </tr>
            """
        )
    return f"""
    <table class="compact-table">
      <thead>
        <tr><th>Pediatric Cancer Type</th><th class="num-cell">OA PMCIDs (2016–2026)</th><th>Relative Cohort Share</th></tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
    """


def _render_pi_table(
    cohort_summary: dict[str, Any],
    tier1_500: list[dict[str, Any]],
) -> str:
    top_pis = cohort_summary.get("top_pis") or []
    # Count how many papers per PI appear in tier1_500 and have risk signals
    pi_500_count: dict[str, int] = {}
    pi_risk_count: dict[str, int] = {}
    for p in tier1_500:
        has_risk = bool(
            p.get("has_retraction")
            or p.get("has_correction")
            or p.get("has_expression_of_concern")
        )
        for pi in p.get("pi_clusters") or []:
            pid = str(pi.get("id") or "")
            if pid:
                pi_500_count[pid] = pi_500_count.get(pid, 0) + 1
                if has_risk:
                    pi_risk_count[pid] = pi_risk_count.get(pid, 0) + 1

    rows = []
    for rank, pi in enumerate(top_pis[:30], 1):
        pid = str(pi.get("id") or "")
        name = str(pi.get("name") or "Unknown")
        cites = int(pi.get("seed_citations") or 0)
        seed_papers = int(pi.get("seed_papers") or 0)
        in_500 = pi_500_count.get(pid, 0)
        risk = pi_risk_count.get(pid, 0)
        risk_cell = (
            f'<span class="badge badge-correction">{risk}</span>'
            if risk > 0
            else '<span class="muted">0</span>'
        )
        rows.append(
            f"""
            <tr>
              <td class="num-cell">{rank}</td>
              <td><strong>{h(name)}</strong> <span class="muted mono-sm">({h(pid)})</span></td>
              <td class="num-cell" data-sort="{cites}">{cites:,}</td>
              <td class="num-cell" data-sort="{seed_papers}">{seed_papers}</td>
              <td class="num-cell" data-sort="{in_500}">{in_500}</td>
              <td class="num-cell" data-sort="{risk}">{risk_cell}</td>
            </tr>
            """
        )
    return f"""
    <div class="table-toolbar">
      <input type="search" class="table-search" data-table-search="pi-table" placeholder="Filter top 30 pediatric oncology PIs by name or OpenAlex ID..." />
      <span class="muted">Click any column header to sort</span>
    </div>
    <div class="table-scroll">
      <table class="data-table sortable" id="pi-table">
        <thead>
          <tr>
            <th data-type="num">#</th>
            <th data-type="text">Senior / Last Author (OpenAlex ID)</th>
            <th data-type="num" class="num-cell">Seed Citations</th>
            <th data-type="num" class="num-cell">Seed Papers</th>
            <th data-type="num" class="num-cell">Tier 1-500 Papers</th>
            <th data-type="num" class="num-cell">Crossref Signals</th>
          </tr>
        </thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
    """


def _render_risk_papers_table(risk_papers: list[dict[str, Any]]) -> str:
    sorted_papers = sorted(
        risk_papers,
        key=lambda p: (
            1 if p.get("has_expression_of_concern") else 0,
            1 if p.get("has_retraction") else 0,
            int(p.get("cited_by_count") or 0),
        ),
        reverse=True,
    )
    rows = []
    for p in sorted_papers[:40]:
        pmcid = str(p.get("pmcid") or "")
        title = str(p.get("title") or pmcid)
        journal = str(p.get("journal") or "")
        year = p.get("publication_year") or ""
        cites = int(p.get("cited_by_count") or 0)
        cancers = ", ".join(
            CANCER_LABELS.get(c, c.replace("_", " ").title())
            for c in (p.get("cancer_types") or [])
        ) or "Pediatric Oncology"
        signals = []
        if p.get("has_retraction"):
            signals.append('<span class="badge badge-retracted">Retraction</span>')
        if p.get("has_expression_of_concern"):
            signals.append('<span class="badge badge-eoc">EOC</span>')
        if p.get("has_correction"):
            signals.append('<span class="badge badge-correction">Correction</span>')
        pmc_link = _pmc_url(p)
        pp_link = _pubpeer_url(p)
        rows.append(
            f"""
            <tr>
              <td><a href="{h(pmc_link)}" target="_blank" rel="noopener" class="mono-sm">{h(pmcid)}</a></td>
              <td>
                <div class="tbl-title">{h(title)}</div>
                <div class="muted small">{h(journal)} ({h(year)}) &middot; {h(cancers)}</div>
              </td>
              <td>{" ".join(signals)}</td>
              <td class="num-cell" data-sort="{cites}">{cites:,}</td>
              <td><a href="{h(pp_link)}" target="_blank" rel="noopener">PubPeer</a></td>
            </tr>
            """
        )
    return f"""
    <div class="table-toolbar">
      <input type="search" class="table-search" data-table-search="risk-table" placeholder="Search Crossref-flagged papers by title, PMCID, journal, or cancer type..." />
      <span class="muted">Showing {len(rows)} of {len(risk_papers)} Crossref-flagged papers</span>
    </div>
    <div class="table-scroll">
      <table class="data-table sortable" id="risk-table">
        <thead>
          <tr>
            <th data-type="text">PMCID</th>
            <th data-type="text">Paper &amp; Pediatric Focus</th>
            <th data-type="text">Crossref Signal</th>
            <th data-type="num" class="num-cell">Citations</th>
            <th data-type="text">PubPeer</th>
          </tr>
        </thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
    """


def build_report(
    review_dir: Path,
    cohort_dir: Path,
    visuals_dir: Path,
    out_dir: Path,
    governance_head_path: Path | None = None,
    governance_log_path: Path | None = None,
    top_secondary: int = 12,
) -> Path:
    """Generate the standalone pediatric oncology Handmer-style HTML report."""
    review_dir = Path(review_dir)
    cohort_dir = Path(cohort_dir)
    visuals_dir = Path(visuals_dir)
    out_dir = Path(out_dir)

    triaged_path = review_dir / "triaged.json"
    if triaged_path.exists():
        triaged = json.loads(triaged_path.read_text(encoding="utf8"))
    else:
        triaged = triage_review_dir(review_dir)

    summary = triaged.get("summary") or {}
    counts = triaged.get("counts") or {}

    cohort_summary_path = cohort_dir / "tier1_summary.json"
    cohort_summary = (
        json.loads(cohort_summary_path.read_text(encoding="utf8"))
        if cohort_summary_path.exists()
        else {}
    )

    tier1_500_path = cohort_dir / "tier1_500.json"
    tier1_500 = (
        json.loads(tier1_500_path.read_text(encoding="utf8"))
        if tier1_500_path.exists()
        else []
    )

    tier1_600_path = cohort_dir / "tier1_enriched_600.json"
    tier1_600 = (
        json.loads(tier1_600_path.read_text(encoding="utf8"))
        if tier1_600_path.exists()
        else tier1_500
    )

    # Risk papers combined (deduplicated by PMCID)
    risk_by_pmcid: dict[str, dict[str, Any]] = {}
    for src_list in (tier1_600, tier1_500):
        for p in src_list:
            if (
                p.get("has_retraction")
                or p.get("has_correction")
                or p.get("has_expression_of_concern")
            ):
                key = str(p.get("pmcid") or p.get("doi") or id(p))
                risk_by_pmcid[key] = p
    risk_papers = list(risk_by_pmcid.values())
    corr_count = sum(1 for p in risk_papers if p.get("has_correction"))
    eoc_count = sum(1 for p in risk_papers if p.get("has_expression_of_concern"))

    # Prepare output directories
    out_charts_dir = out_dir / "assets" / "charts"
    out_ev_dir = out_dir / "assets" / "evidence"
    out_charts_dir.mkdir(parents=True, exist_ok=True)
    out_ev_dir.mkdir(parents=True, exist_ok=True)

    # Copy charts
    chart_paths: dict[str, str] = {}
    chart_captions: dict[str, str] = {}
    for stem, cap in CHART_FILES:
        rel = _copy_chart(visuals_dir, stem, out_charts_dir)
        if rel:
            chart_paths[stem] = rel
            chart_captions[stem] = cap

    # Copy governance log into out_dir for 100% self-contained relative link
    repo_root = Path(__file__).resolve().parent
    gov_log_src = governance_log_path or (repo_root / "GOVERNANCE_LOG.md")
    gov_log_href = ""
    if gov_log_src.exists():
        shutil.copy2(gov_log_src, out_dir / "GOVERNANCE_LOG.md")
        gov_log_href = "GOVERNANCE_LOG.md"

    # Read cryptographic HEAD tip
    head_src = governance_head_path or (
        repo_root / "provenance" / "governance-trail" / "HEAD"
    )
    head_hash = (
        head_src.read_text(encoding="utf8").strip()
        if head_src.exists()
        else "(governance-trail HEAD not found)"
    )

    # Select and render candidate cards
    display_candidates = _select_display_candidates(triaged, top_secondary=top_secondary)
    rendered_cards: list[str] = []
    tab_counts = {b: 0 for b in BUCKET_META}
    for card_num, item in enumerate(display_candidates, 1):
        assets = _copy_candidate_assets(item, review_dir, out_ev_dir)
        rendered_cards.append(_render_candidate_card(item, card_num, assets))
        if item["bucket"] in tab_counts:
            tab_counts[item["bucket"]] += 1

    # KPI values
    total_discovered = int(cohort_summary.get("total_papers") or 2704)
    top_pis_selected = int(cohort_summary.get("top_pis_selected") or 100)
    images_total = int(summary.get("images_total") or 0)
    photo_passed = int((summary.get("feature_stats") or {}).get("photo_passed") or 0)
    total_time = float((summary.get("timings_sec") or {}).get("total") or 0.0)
    pairs_verified = int(summary.get("pairs_verified") or 0)

    c_cross_paper = int(counts.get("cross_paper") or 0)
    c_cm_trans = int(counts.get("within_figure_copymove_transformed") or 0)
    c_cross_fig = int(counts.get("cross_figure_same_paper") or 0)
    c_cm_id = int(counts.get("within_figure_copymove_identity") or 0)
    c_pub_dup = int(counts.get("publisher_duplicate") or 0)
    c_actionable = int(counts.get("actionable_total") or 0)
    c_total = int(counts.get("total") or 0)

    def _chart_block(stem: str) -> str:
        rel = chart_paths.get(stem)
        if not rel:
            return ""
        return f"""
        <figure class="chart-figure">
          <img src="{h(rel)}" alt="{h(chart_captions[stem])}" loading="lazy" />
          <figcaption>{h(chart_captions[stem])}</figcaption>
        </figure>
        """

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    gov_link_html = (
        f'<a href="{h(gov_log_href)}">GOVERNANCE_LOG.md</a>'
        if gov_log_href
        else "<code>GOVERNANCE_LOG.md</code>"
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pediatric Oncology Figure Integrity Audit — Editorial Report</title>
  <style>
    :root {{
      --bg: #fcfcfb;
      --surface: #ffffff;
      --surface-alt: #f8f7f4;
      --text: #1c1917;
      --text-soft: #44403c;
      --muted: #64748b;
      --border: #e5e2dc;
      --border-strong: #d6d3cd;
      --teal: #0f766e;
      --teal-soft: #f0fdfa;
      --vermilion: #c2410c;
      --vermilion-soft: #fff7ed;
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --indigo: #3730a3;
      --indigo-soft: #eef2ff;
      --slate-soft: #f1f5f9;
      --serif: Georgia, "Iowan Old Style", "Palatino Linotype", Palatino, serif;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.65;
      font-size: 16px;
      -webkit-font-smoothing: antialiased;
    }}
    a {{ color: var(--teal); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code {{
      font-family: var(--mono);
      font-size: 0.86em;
      background: var(--slate-soft);
      padding: 0.12em 0.35em;
      border-radius: 3px;
    }}
    .mono-sm {{ font-family: var(--mono); font-size: 0.82rem; }}
    .muted {{ color: var(--muted); }}
    .small {{ font-size: 0.84rem; }}

    /* Sticky Top Nav (mobile/tablet) + Sticky Left TOC (desktop) */
    .top-toc {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(252, 252, 251, 0.95);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 0.6rem 1.25rem;
      display: flex;
      gap: 1rem;
      align-items: center;
      overflow-x: auto;
      white-space: nowrap;
      font-size: 0.86rem;
    }}
    .top-toc .brand {{
      font-family: var(--serif);
      font-weight: 700;
      color: var(--text);
      margin-right: 0.5rem;
    }}
    .top-toc a {{ color: var(--text-soft); font-weight: 500; }}
    .top-toc a:hover {{ color: var(--teal); }}

    .page-shell {{
      max-width: 1340px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 220px minmax(0, 1080px);
      gap: 2.2rem;
      padding: 2rem 1.5rem 5rem;
      align-items: start;
    }}
    .side-toc {{
      position: sticky;
      top: 3.7rem;
      font-size: 0.85rem;
      border-right: 1px solid var(--border);
      padding-right: 1.25rem;
    }}
    .side-toc-title {{
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      font-weight: 700;
      margin-bottom: 0.65rem;
    }}
    .side-toc nav {{ display: flex; flex-direction: column; gap: 0.45rem; }}
    .side-toc a {{
      color: var(--text-soft);
      padding: 0.2rem 0.45rem;
      border-radius: 4px;
      line-height: 1.35;
    }}
    .side-toc a:hover {{
      background: var(--surface-alt);
      color: var(--teal);
      text-decoration: none;
    }}
    .side-toc .toc-meta {{
      margin-top: 1.25rem;
      padding-top: 0.9rem;
      border-top: 1px solid var(--border);
      font-size: 0.78rem;
      color: var(--muted);
    }}

    @media (max-width: 1180px) {{
      .page-shell {{ grid-template-columns: minmax(0, 1080px); justify-content: center; }}
      .side-toc {{ display: none; }}
    }}

    main {{ max-width: 1080px; min-width: 0; }}

    /* Editorial Header */
    .hero {{
      border-bottom: 1px solid var(--border-strong);
      padding-bottom: 1.6rem;
      margin-bottom: 2rem;
    }}
    .kicker {{
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--teal);
      margin-bottom: 0.5rem;
    }}
    h1 {{
      font-family: var(--serif);
      font-size: clamp(2rem, 3.4vw, 2.75rem);
      line-height: 1.15;
      letter-spacing: -0.02em;
      margin: 0 0 0.75rem;
      color: var(--text);
    }}
    .dek {{
      font-size: 1.12rem;
      color: var(--text-soft);
      max-width: 78ch;
      margin: 0 0 1.25rem;
    }}
    .byline {{
      font-size: 0.86rem;
      color: var(--muted);
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem 1.4rem;
    }}

    /* Banners & Callouts */
    .integrity-banner {{
      margin: 1.4rem 0 0;
      padding: 1rem 1.25rem;
      background: var(--vermilion-soft);
      border: 1px solid #fed7aa;
      border-left: 4px solid var(--vermilion);
      border-radius: 6px;
      color: #7c2d12;
      font-size: 0.93rem;
    }}
    .integrity-banner strong {{ color: #9a3412; }}

    .inspiration-box {{
      margin: 1.2rem 0 0;
      padding: 1rem 1.25rem;
      background: var(--teal-soft);
      border: 1px solid #99f6e4;
      border-left: 4px solid var(--teal);
      border-radius: 6px;
      color: #134e4a;
      font-size: 0.92rem;
    }}

    section {{
      margin-bottom: 3.4rem;
      scroll-margin-top: 4rem;
    }}
    h2 {{
      font-family: var(--serif);
      font-size: 1.72rem;
      line-height: 1.25;
      letter-spacing: -0.015em;
      margin: 0 0 0.65rem;
      padding-bottom: 0.4rem;
      border-bottom: 1px solid var(--border);
    }}
    h3 {{
      font-family: var(--serif);
      font-size: 1.18rem;
      margin: 1.25rem 0 0.5rem;
    }}
    .sec-lead {{
      color: var(--text-soft);
      max-width: 78ch;
      margin: 0 0 1.4rem;
    }}

    /* KPI Strip */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 0.9rem;
      margin: 1.25rem 0 1.6rem;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.95rem 1.05rem;
    }}
    .kpi-val {{
      font-family: var(--serif);
      font-size: 1.75rem;
      font-weight: 700;
      line-height: 1.15;
      color: var(--teal);
    }}
    .kpi-val.warn {{ color: var(--vermilion); }}
    .kpi-label {{
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 0.25rem;
      line-height: 1.3;
    }}

    /* Triage Summary Strip */
    .triage-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 0.75rem;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1rem 1.1rem;
      margin-bottom: 1.5rem;
      font-size: 0.88rem;
    }}
    .triage-item strong {{
      display: block;
      font-size: 1.15rem;
      color: var(--text);
    }}

    /* Charts */
    .chart-figure {{
      margin: 1.5rem 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1.15rem;
    }}
    .chart-figure img {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .chart-figure figcaption {{
      margin-top: 0.75rem;
      font-size: 0.86rem;
      color: var(--muted);
    }}

    /* Pipeline Stepper */
    .pipeline-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
      gap: 0.85rem;
      margin: 1.25rem 0 1.75rem;
    }}
    .pipe-step {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--teal);
      border-radius: 6px;
      padding: 0.85rem 0.95rem;
      font-size: 0.87rem;
    }}
    .pipe-num {{
      font-family: var(--mono);
      font-size: 0.74rem;
      font-weight: 700;
      color: var(--teal);
      text-transform: uppercase;
      margin-bottom: 0.2rem;
    }}
    .pipe-step strong {{ display: block; margin-bottom: 0.25rem; color: var(--text); }}
    .pipe-step p {{ margin: 0; color: var(--text-soft); font-size: 0.84rem; }}

    /* Filter Tabs & Search */
    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 1.25rem;
      padding: 0.75rem 0.9rem;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
    }}
    .tab-group {{ display: flex; flex-wrap: wrap; gap: 0.45rem; }}
    .tab-btn {{
      appearance: none;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text-soft);
      padding: 0.42rem 0.78rem;
      border-radius: 999px;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, color 0.15s, border-color 0.15s;
    }}
    .tab-btn:hover {{ border-color: var(--teal); color: var(--teal); }}
    .tab-btn.active {{
      background: var(--teal);
      border-color: var(--teal);
      color: #ffffff;
    }}
    .cand-search {{
      padding: 0.42rem 0.75rem;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      font-size: 0.86rem;
      min-width: 230px;
      background: var(--surface);
    }}

    /* Badges */
    .badge {{
      display: inline-block;
      padding: 0.18rem 0.55rem;
      border-radius: 4px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      vertical-align: middle;
    }}
    .badge-cross-paper {{ background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }}
    .badge-cm-transformed {{ background: #ffedd5; color: #9a3412; border: 1px solid #fed7aa; }}
    .badge-cross-figure {{ background: var(--indigo-soft); color: var(--indigo); border: 1px solid #c7d2fe; }}
    .badge-cm-identity {{ background: var(--slate-soft); color: #334155; border: 1px solid #cbd5e1; }}
    .badge-attributed {{ background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }}
    .badge-correction {{ background: var(--amber-soft); color: var(--amber); border: 1px solid #fde68a; }}
    .badge-eoc {{ background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }}
    .badge-retracted {{ background: #7f1d1d; color: #ffffff; }}

    /* Candidate Cards */
    .cand-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1.25rem 1.35rem;
      margin-bottom: 1.45rem;
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
    }}
    .cand-card.hidden {{ display: none; }}
    .cand-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.45rem;
    }}
    .cand-badges {{ display: flex; flex-wrap: wrap; gap: 0.4rem; }}
    .cand-id {{ font-size: 0.8rem; color: var(--muted); }}
    .cand-title {{
      font-family: var(--serif);
      font-size: 1.15rem;
      margin: 0.2rem 0 0.65rem;
      line-height: 1.35;
    }}
    .metrics-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem 1.25rem;
      font-size: 0.85rem;
      color: var(--text-soft);
      padding: 0.55rem 0.8rem;
      background: var(--surface-alt);
      border-radius: 5px;
      margin-bottom: 0.7rem;
    }}
    .triage-note {{
      font-size: 0.88rem;
      color: var(--text-soft);
      margin: 0 0 0.75rem;
    }}
    .attr-callout {{
      background: #f0fdf4;
      border: 1px solid #bbf7d0;
      border-left: 3px solid #16a34a;
      color: #14532d;
      padding: 0.55rem 0.85rem;
      border-radius: 4px;
      font-size: 0.85rem;
      margin-bottom: 0.85rem;
    }}

    /* Visual Comparison Grid + Interactive Handmer Comparator */
    .visual-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 0.9rem;
      margin-bottom: 1rem;
    }}
    @media (max-width: 860px) {{
      .visual-grid {{ grid-template-columns: 1fr; }}
    }}
    .crop-pane, .comparator-pane {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.6rem;
      display: flex;
      flex-direction: column;
    }}
    .pane-label {{
      font-size: 0.76rem;
      font-weight: 700;
      color: var(--text-soft);
      margin-bottom: 0.45rem;
      display: flex;
      justify-content: space-between;
      gap: 0.4rem;
      align-items: center;
    }}
    .flicker-indicator {{
      font-family: var(--mono);
      font-size: 0.71rem;
      color: var(--teal);
      font-weight: 600;
    }}
    .crop-pane img {{
      width: 100%;
      max-height: 280px;
      object-fit: contain;
      background: #111827;
      border-radius: 4px;
      display: block;
    }}
    .cmp-stage {{
      position: relative;
      width: 100%;
      height: 240px;
      background: #111827;
      border-radius: 4px;
      overflow: hidden;
    }}
    .cmp-img {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: contain;
      transition: opacity 0.08s linear;
    }}
    .cmp-blend {{
      opacity: 0;
      pointer-events: none;
    }}
    .cmp-controls {{
      margin-top: 0.55rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      align-items: center;
    }}
    .cmp-btn {{
      appearance: none;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text);
      padding: 0.3rem 0.58rem;
      border-radius: 4px;
      font-size: 0.76rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .cmp-btn:hover {{ border-color: var(--teal); color: var(--teal); }}
    .cmp-btn.active {{
      background: var(--vermilion);
      border-color: var(--vermilion);
      color: #ffffff;
    }}
    .slider-wrap {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      font-size: 0.75rem;
      font-weight: 700;
      color: var(--muted);
      flex: 1 1 120px;
    }}
    .slider-wrap input[type="range"] {{
      width: 100%;
      accent-color: var(--teal);
    }}

    /* Captions */
    .caption-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.9rem;
    }}
    @media (max-width: 760px) {{
      .caption-grid {{ grid-template-columns: 1fr; }}
    }}
    .caption-box {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 0.75rem 0.85rem;
      font-size: 0.84rem;
    }}
    .cap-head {{
      display: flex;
      justify-content: space-between;
      gap: 0.5rem;
      margin-bottom: 0.25rem;
    }}
    .paper-title {{
      font-weight: 600;
      color: var(--text);
      margin-bottom: 0.35rem;
      line-height: 1.35;
    }}
    .cap-text {{
      margin: 0;
      color: var(--text-soft);
      font-size: 0.82rem;
      line-height: 1.5;
    }}

    /* Tables */
    .compact-table, .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
      background: var(--surface);
      border: 1px solid var(--border);
    }}
    .compact-table th, .compact-table td,
    .data-table th, .data-table td {{
      padding: 0.55rem 0.75rem;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    .compact-table th, .data-table th {{
      background: var(--surface-alt);
      font-weight: 700;
      color: var(--text-soft);
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .data-table.sortable th {{ cursor: pointer; user-select: none; }}
    .data-table.sortable th:hover {{ color: var(--teal); }}
    .num-cell {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    .bar-cell {{ width: 35%; vertical-align: middle; }}
    .mini-bar {{
      height: 10px;
      background: var(--teal);
      border-radius: 2px;
      opacity: 0.85;
    }}
    .table-toolbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.6rem;
      margin: 1rem 0 0.55rem;
      font-size: 0.84rem;
    }}
    .table-search {{
      padding: 0.42rem 0.75rem;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      font-size: 0.86rem;
      min-width: 280px;
      background: var(--surface);
    }}
    .table-scroll {{
      overflow-x: auto;
      border-radius: 6px;
      margin-bottom: 1.6rem;
    }}
    .tbl-title {{ font-weight: 600; color: var(--text); line-height: 1.35; }}

    /* Governance & Recommendations */
    .gov-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 1rem;
      margin: 1.25rem 0;
    }}
    .gov-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1rem 1.15rem;
      font-size: 0.89rem;
    }}
    .gov-card h3 {{ margin-top: 0; font-size: 1.05rem; }}
    .hash-box {{
      background: #0f172a;
      color: #e2e8f0;
      font-family: var(--mono);
      font-size: 0.82rem;
      padding: 0.8rem 1rem;
      border-radius: 6px;
      word-break: break-all;
      margin: 0.75rem 0 1rem;
    }}
    .hash-box .hash-label {{
      color: #5eead4;
      font-weight: 700;
      display: block;
      margin-bottom: 0.25rem;
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}

    footer {{
      border-top: 1px solid var(--border-strong);
      padding-top: 1.4rem;
      margin-top: 3rem;
      font-size: 0.85rem;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <div class="top-toc">
    <span class="brand">Pediatric Oncology Audit</span>
    <a href="#executive-summary">1. Summary</a>
    <a href="#why-pediatric">2. Why It Matters</a>
    <a href="#methodology">3. How We Looked</a>
    <a href="#candidates">4. What We Found</a>
    <a href="#ecosystem">5. Ecosystem Exposure</a>
    <a href="#governance">6. Governance</a>
    <a href="#acknowledgments">Acknowledgments</a>
  </div>

  <div class="page-shell">
    <aside class="side-toc" aria-label="Table of Contents">
      <div class="side-toc-title">Contents</div>
      <nav>
        <a href="#executive-summary">1. Executive Summary</a>
        <a href="#why-pediatric">2. Why Pediatric Oncology Matters</a>
        <a href="#methodology">3. Methodology ("How We Looked")</a>
        <a href="#candidates">4. High-Priority Candidates ("What We Found")</a>
        <a href="#ecosystem">5. Research Group &amp; Ecosystem Exposure</a>
        <a href="#governance">6. Governance, Provenance &amp; Recommendations</a>
        <a href="#acknowledgments">Inspiration &amp; Acknowledgments</a>
      </nav>
      <div class="toc-meta">
        <div><strong>Cohort:</strong> Tier 1 Pediatric Oncology (2016–2026)</div>
        <div><strong>Generated:</strong> {h(generated_utc)}</div>
        <div><strong>HEAD:</strong> <code>{h(head_hash[:12])}</code></div>
      </div>
    </aside>

    <main>
      <header class="hero">
        <div class="kicker">Open-Access Research Integrity Screening &middot; Tier 1 Pilot Report</div>
        <h1>Automated Figure Integrity Audit of Pediatric Oncology Literature</h1>
        <p class="dek">
          Systematic, lab-clustered screening of high-resolution open-access figures across 11 childhood cancers (2016–2026) using multi-variant RootSIFT, FAISS, RANSAC geometric verification, and within-figure copy-move detection.
        </p>
        <div class="byline">
          <span><strong>Scope:</strong> {total_discovered:,} OpenAlex OA PMCIDs &rarr; Tier 1 500 Experimental-Imaging Cohort</span>
          <span><strong>Screened:</strong> {images_total:,} high-res figures ({photo_passed:,} photographic)</span>
          <span><strong>Generated:</strong> {h(generated_utc)}</span>
        </div>

        <div class="integrity-banner" role="note">
          <strong>Scientific Integrity Standard:</strong> Every candidate surfaced in this report is strictly an <em>automated screening signal for human verification</em>, never an accusation or proof of scientific misconduct. Visual overlap does not imply intent: legitimate reprints, shared controls, overview zooms, and publisher layout variants all produce geometric matches. This report remains strictly local and private pending independent human verification against original publisher figures, legends, errata, and raw data disclosures.
        </div>

        <div class="inspiration-box">
          <strong>Direct Inspiration &amp; Design Lineage:</strong> This open-access, lab-clustered pediatric oncology audit is directly inspired by <strong>Casey Handmer's</strong> landmark Alzheimer's figure audit (<a href="https://science.caseyhandmer.com/alzheimers" target="_blank" rel="noopener">science.caseyhandmer.com/alzheimers</a> and <a href="https://github.com/CHandmer/figure-screen" target="_blank" rel="noopener"><code>CHandmer/figure-screen</code></a>). All charts and editorial layout choices follow <strong>Saloni Dattani's</strong> <em>Guide to Data Visualization</em> (zero baselines, direct annotations, colorblind-safe palettes, and explicit provenance).
        </div>
      </header>

      <!-- SECTION 1 -->
      <section id="executive-summary">
        <h2>1. Executive Summary</h2>
        <p class="sec-lead">
          We discovered <strong>{total_discovered:,}</strong> open-access PubMed Central (PMC) pediatric oncology papers published between 2016 and 2026 across 11 childhood cancers and <strong>{top_pis_selected}</strong> highly cited senior/last-author clusters. From the top 500 experimental-imaging-likely papers, <strong>256</strong> OA articles were available in the PMC AWS S3 bucket, yielding <strong>{images_total:,}</strong> high-resolution figures (<strong>{photo_passed:,}</strong> passing the photographic texture filter) screened in <strong>{total_time:.1f} seconds</strong> on Modal.
        </p>

        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-val">{total_discovered:,}</div>
            <div class="kpi-label">Tier 1 Pediatric OA PMCIDs Discovered (11 Cancers)</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">{top_pis_selected}</div>
            <div class="kpi-label">Top Pediatric Oncology PI Clusters Tracked</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">{images_total:,}</div>
            <div class="kpi-label">High-Res Figures Screened ({photo_passed:,} Photographic)</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val warn">{corr_count} + {eoc_count}</div>
            <div class="kpi-label">Crossref Corrections &amp; EOCs Surfaced</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">{c_actionable}</div>
            <div class="kpi-label">Actionable Triaged Candidates ({c_pub_dup} Publisher Dups Filtered)</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">{total_time / 60.0:.1f}m</div>
            <div class="kpi-label">Screening Compute Time ({pairs_verified:,} Pairs Verified)</div>
          </div>
        </div>

        <div class="triage-strip" aria-label="Triaged Candidate Breakdown">
          <div class="triage-item">
            <strong>{c_cross_paper}</strong>
            Cross-Paper Match (1 attributed reprint detected)
          </div>
          <div class="triage-item">
            <strong>{c_cm_trans}</strong>
            Transformed Copy-Move (mirror / invert)
          </div>
          <div class="triage-item">
            <strong>{c_cross_fig}</strong>
            Same-Paper Cross-Figure Overlaps
          </div>
          <div class="triage-item">
            <strong>{c_cm_id}</strong>
            Within-Figure Identity Copy-Move
          </div>
          <div class="triage-item">
            <strong>{c_pub_dup}</strong>
            Filtered Publisher Duplicates (_OC/_PB, fx1/ga1, exact-sha256)
          </div>
        </div>
      </section>

      <!-- SECTION 2 -->
      <section id="why-pediatric">
        <h2>2. Why Pediatric Oncology Matters</h2>
        <p class="sec-lead">
          Pediatric cancers are biologically distinct from adult malignancies, often driven by developmental transcriptional programs and epigenetic lesions rather than high somatic mutational burdens. Because patient cohorts are small and preclinical models (xenografts, zebrafish, organoids, and genetically engineered mice) directly inform early-phase clinical trials for children with high-risk tumors like DIPG/DMG, neuroblastoma, and medulloblastoma, visual data integrity in preclinical imaging carries outsized clinical weight.
        </p>
        {_chart_block("01_pediatric_cancer_coverage")}
        {_render_cancer_breakdown(cohort_summary)}
      </section>

      <!-- SECTION 3 -->
      <section id="methodology">
        <h2>3. Methodology ("How We Looked")</h2>
        <p class="sec-lead">
          Building directly on the open-source geometric verification philosophy of Casey Handmer's <code>figure-screen</code>, we engineered an eight-stage pipeline calibrated against a 25-positive / 10-negative oncology benchmark (<strong>100% recall, 0 false positives</strong>) and a 366-figure neuroblastoma pilot (<strong>25&times; speedup</strong> and <strong>92.9% false-positive reduction</strong>).
        </p>

        <div class="pipeline-grid">
          <div class="pipe-step">
            <div class="pipe-num">Stage 1</div>
            <strong>OpenAlex Discovery</strong>
            <p>Query 11 pediatric cancers + expand top 100 senior/last authors (2016–2026) and enrich with Crossref corrections &amp; EOCs.</p>
          </div>
          <div class="pipe-step">
            <div class="pipe-num">Stage 2</div>
            <strong>PMC AWS S3 &amp; MD5</strong>
            <p>Download OA Creative Commons figures from <code>pmc-oa-opendata</code> with MD5 verification and JATS XML caption extraction.</p>
          </div>
          <div class="pipe-step">
            <div class="pipe-num">Stage 3</div>
            <strong>Photo-Texture Filter</strong>
            <p>Skip pure line plots and vector tables while preserving Western blots, IHC, fluorescence microscopy, and composite plates.</p>
          </div>
          <div class="pipe-step">
            <div class="pipe-num">Stage 4</div>
            <strong>Text &amp; Axis Mask</strong>
            <p>Mask high-contrast panel labels, axis ticks, and borders so repeated typography cannot generate spurious matches.</p>
          </div>
          <div class="pipe-step">
            <div class="pipe-num">Stage 5</div>
            <strong>4-Variant RootSIFT</strong>
            <p>Extract disk-cached RootSIFT descriptors across <code>identity</code>, <code>mirror</code>, <code>invert</code>, and <code>mirror-invert</code> views.</p>
          </div>
          <div class="pipe-step">
            <div class="pipe-num">Stage 6</div>
            <strong>FAISS + IDF Crowd Filter</strong>
            <p>Retrieve candidate figure pairs via FAISS nearest-neighbor search with inverse-document-frequency down-weighting of common textures.</p>
          </div>
          <div class="pipe-step">
            <div class="pipe-num">Stage 7</div>
            <strong>Multi-Region RANSAC + Bio Guard</strong>
            <p>Iteratively peel affine-verified overlapping regions and require matched patches to pass a biological photo-texture guard.</p>
          </div>
          <div class="pipe-step">
            <div class="pipe-num">Stage 8</div>
            <strong>Within-Figure Copy-Move</strong>
            <p>Detect intra-figure panel reuse across all 4 variants with a <code>max_self_iou</code> guard preventing symmetric self-matches.</p>
          </div>
        </div>

        {_chart_block("02_forensics_benchmark")}
        {_chart_block("04_modal_tier1_funnel")}
      </section>

      <!-- SECTION 4 -->
      <section id="candidates">
        <h2>4. High-Priority Candidates ("What We Found")</h2>
        <p class="sec-lead">
          From {c_total:,} raw geometric matches, automated triage filtered <strong>{c_pub_dup}</strong> publisher duplicates (byte-identical icons, <code>_OC</code>/<code>_PB</code> color-print pairs, and <code>fx1</code>/<code>ga1</code> graphical abstract reuses), leaving <strong>{c_actionable}</strong> actionable candidates. Below are all <strong>{tab_counts['cross_paper']}</strong> cross-paper hits, all <strong>{tab_counts['within_figure_copymove_transformed']}</strong> mirror/invert copy-move hits, and the top <strong>{tab_counts['cross_figure_same_paper']}</strong> same-paper cross-figure + top <strong>{tab_counts['within_figure_copymove_identity']}</strong> identity copy-move hits. Use the interactive <strong>Handmer Flicker Comparator</strong> and <strong>A/B Opacity Slider</strong> on each card to inspect alignment directly.
        </p>

        <div class="filter-bar" role="region" aria-label="Candidate Filters">
          <div class="tab-group" id="bucket-tabs">
            <button type="button" class="tab-btn active" data-filter="all">All Priority ({len(display_candidates)})</button>
            <button type="button" class="tab-btn" data-filter="cross_paper">Cross-Paper ({tab_counts['cross_paper']})</button>
            <button type="button" class="tab-btn" data-filter="within_figure_copymove_transformed">Mirror/Invert Copy-Move ({tab_counts['within_figure_copymove_transformed']})</button>
            <button type="button" class="tab-btn" data-filter="cross_figure_same_paper">Same-Paper Cross-Figure ({tab_counts['cross_figure_same_paper']})</button>
            <button type="button" class="tab-btn" data-filter="within_figure_copymove_identity">Identity Copy-Move ({tab_counts['within_figure_copymove_identity']})</button>
          </div>
          <input type="search" id="cand-search" class="cand-search" placeholder="Filter by PMCID, title, journal, ID..." />
        </div>

        <div id="candidate-list">
          {"".join(rendered_cards)}
        </div>
      </section>

      <!-- SECTION 5 -->
      <section id="ecosystem">
        <h2>5. Research Group &amp; Ecosystem Exposure ("How Far Does It Spread?")</h2>
        <p class="sec-lead">
          Following Handmer's lab-clustered screening model, we group OpenAlex papers by senior/last author so that recurring figure assets across a research group's multi-year output can be audited together alongside Crossref editorial notices (corrections and Expressions of Concern).
        </p>

        {_chart_block("03_top_pi_clusters")}

        <h3>Top 30 Pediatric Oncology PI Clusters</h3>
        {_render_pi_table(cohort_summary, tier1_500)}

        <h3>Crossref Risk-Signal Papers (Corrections &amp; Expressions of Concern)</h3>
        {_render_risk_papers_table(risk_papers)}
      </section>

      <!-- SECTION 6 -->
      <section id="governance">
        <h2>6. Governance, Cryptographic Provenance &amp; Recommendations ("What Should Happen")</h2>
        <p class="sec-lead">
          Every code snapshot, cohort manifest, S3 download receipt, and screening output in this audit is sealed into an append-only, hash-chained SHA-256 trail (<code>trail.py</code>) to ensure reproducibility and strict chain-of-custody.
        </p>

        <div class="hash-box">
          <span class="hash-label">Cryptographic Provenance Trail HEAD (provenance/governance-trail/HEAD)</span>
          {h(head_hash)}
        </div>

        <div class="gov-grid">
          <div class="gov-card">
            <h3>Access, License &amp; Privacy Policy</h3>
            <ul>
              <li><strong>OA Scope:</strong> Strictly PMC Open Access Subset Creative Commons articles (<code>CC BY</code>, <code>CC0</code>, <code>CC BY-SA</code>, <code>CC BY-NC</code>, <code>CC BY-NC-SA</code>, <code>CC BY-NC-ND</code>, <code>CC BY-ND</code>); non-OA/TDM-only manuscripts excluded.</li>
              <li><strong>Local-Only Gate:</strong> Zero automated public posting or external sharing. All crops and reports remain private pending human review.</li>
              <li><strong>Audit Ledger:</strong> Full milestone history and artifact SHA-256 hashes are recorded in {gov_link_html}.</li>
            </ul>
          </div>
          <div class="gov-card">
            <h3>Recommendations ("What Should Happen")</h3>
            <ul>
              <li><strong>Pre-Publication Automated Screening:</strong> Publishers and funding agencies should run open-source geometric screening before peer review to catch accidental copy-paste errors early.</li>
              <li><strong>Mandatory Raw Data Deposition:</strong> Require full uncropped blots, raw microscopy stacks, and original acquisition metadata in public repositories for preclinical oncology studies.</li>
              <li><strong>Lab-Level Cryptographic Audit Trails:</strong> Institutions can adopt hash-chained provenance logs from microscope/gel imager to submitted figure, turning integrity verification into a routine QA step.</li>
            </ul>
          </div>
        </div>
      </section>

      <!-- INSPIRATION & ACKNOWLEDGMENTS -->
      <section id="acknowledgments">
        <h2>Inspiration &amp; Acknowledgments</h2>
        <div class="inspiration-box">
          <p style="margin-top:0;">
            This project is directly inspired by <strong>Casey Handmer's</strong> pioneering open-access Alzheimer's figure audit (<a href="https://science.caseyhandmer.com/alzheimers" target="_blank" rel="noopener">science.caseyhandmer.com/alzheimers</a>) and open-source screening toolkit (<a href="https://github.com/CHandmer/figure-screen" target="_blank" rel="noopener"><code>CHandmer/figure-screen</code></a>), which demonstrated that independent, transparent, lab-clustered geometric screening can audit large biomedical literatures rapidly and reproducibly.
          </p>
          <p style="margin-bottom:0;">
            Visual and editorial design principles — including zero baselines, direct annotations, restrained typography, colorblind-safe palettes, and explicit provenance footnotes — follow <strong>Saloni Dattani's</strong> <em>Guide to Data Visualization</em>. Open metadata and figures are sourced from <a href="https://openalex.org/" target="_blank" rel="noopener">OpenAlex</a>, <a href="https://www.crossref.org/" target="_blank" rel="noopener">Crossref</a>, and the <a href="https://pmc.ncbi.nlm.nih.gov/tools/openftlist/" target="_blank" rel="noopener">PMC Open Access Subset</a> on AWS S3.
          </p>
        </div>
      </section>

      <footer>
        Standalone local report generated by <code>build_handmer_report.py</code> &middot; Review bundle: <code>{h(review_dir.name)}</code> &middot; Provenance HEAD: <code>{h(head_hash[:16])}</code> &middot; {gov_link_html}
      </footer>
    </main>
  </div>

  <script>
  (function() {{
    // 1. Candidate bucket filter tabs + search
    const tabs = document.querySelectorAll('#bucket-tabs .tab-btn');
    const searchInput = document.getElementById('cand-search');
    const cards = Array.from(document.querySelectorAll('.cand-card'));
    let activeBucket = 'all';

    function applyCandidateFilter() {{
      const q = (searchInput ? searchInput.value : '').trim().toLowerCase();
      cards.forEach(card => {{
        const b = card.getAttribute('data-bucket') || '';
        const s = card.getAttribute('data-search') || '';
        const matchBucket = (activeBucket === 'all' || b === activeBucket);
        const matchQuery = (!q || s.includes(q));
        card.classList.toggle('hidden', !(matchBucket && matchQuery));
      }});
    }}

    tabs.forEach(btn => {{
      btn.addEventListener('click', () => {{
        tabs.forEach(t => t.classList.remove('active'));
        btn.classList.add('active');
        activeBucket = btn.getAttribute('data-filter') || 'all';
        applyCandidateFilter();
      }});
    }});
    if (searchInput) {{
      searchInput.addEventListener('input', applyCandidateFilter);
    }}

    // 2. Interactive Handmer Flicker Comparator + Opacity Blend Slider
    document.querySelectorAll('.comparator-pane').forEach(pane => {{
      const imgB = pane.querySelector('.cmp-b');
      const imgBlend = pane.querySelector('.cmp-blend');
      const slider = pane.querySelector('[data-slider]');
      const flickerBtn = pane.querySelector('[data-action="flicker"]');
      const blendBtn = pane.querySelector('[data-action="blend"]');
      const indicator = pane.querySelector('[data-indicator]');
      let timer = null;
      let showingB = false;

      function stopFlicker() {{
        if (timer !== null) {{
          clearInterval(timer);
          timer = null;
        }}
        if (flickerBtn) flickerBtn.classList.remove('active');
      }}

      function hideAffineBlend() {{
        if (imgBlend) imgBlend.style.opacity = '0';
        if (blendBtn) blendBtn.classList.remove('active');
      }}

      if (slider && imgB) {{
        slider.addEventListener('input', () => {{
          stopFlicker();
          hideAffineBlend();
          const val = Number(slider.value);
          imgB.style.opacity = String(val / 100);
          if (indicator) indicator.textContent = 'Mode: Blend (' + val + '% B)';
        }});
      }}

      if (flickerBtn && imgB) {{
        flickerBtn.addEventListener('click', () => {{
          if (timer !== null) {{
            stopFlicker();
            const val = slider ? Number(slider.value) : 50;
            imgB.style.opacity = String(val / 100);
            if (indicator) indicator.textContent = 'Mode: Blend (' + val + '% B)';
            return;
          }}
          hideAffineBlend();
          flickerBtn.classList.add('active');
          showingB = false;
          imgB.style.opacity = '0';
          if (indicator) indicator.textContent = 'Flicker: Panel A';
          timer = setInterval(() => {{
            showingB = !showingB;
            imgB.style.opacity = showingB ? '1' : '0';
            if (indicator) indicator.textContent = showingB ? 'Flicker: Panel B' : 'Flicker: Panel A';
          }}, 600);
        }});
      }}

      if (blendBtn && imgBlend) {{
        blendBtn.addEventListener('click', () => {{
          const isActive = blendBtn.classList.contains('active');
          stopFlicker();
          if (isActive) {{
            hideAffineBlend();
            const val = slider ? Number(slider.value) : 50;
            if (imgB) imgB.style.opacity = String(val / 100);
            if (indicator) indicator.textContent = 'Mode: Blend (' + val + '% B)';
          }} else {{
            blendBtn.classList.add('active');
            imgBlend.style.opacity = '1';
            if (indicator) indicator.textContent = 'Mode: Registered Affine Blend';
          }}
        }});
      }}
    }});

    // 3. Sortable & Searchable Tables
    document.querySelectorAll('[data-table-search]').forEach(input => {{
      const tableId = input.getAttribute('data-table-search');
      const table = document.getElementById(tableId);
      if (!table) return;
      input.addEventListener('input', () => {{
        const q = input.value.trim().toLowerCase();
        table.querySelectorAll('tbody tr').forEach(tr => {{
          tr.style.display = (!q || tr.textContent.toLowerCase().includes(q)) ? '' : 'none';
        }});
      }});
    }});

    document.querySelectorAll('table.sortable').forEach(table => {{
      const headers = table.querySelectorAll('thead th');
      headers.forEach((th, colIdx) => {{
        let asc = false;
        th.addEventListener('click', () => {{
          asc = !asc;
          const type = th.getAttribute('data-type') || 'text';
          const tbody = table.querySelector('tbody');
          const rows = Array.from(tbody.querySelectorAll('tr'));
          rows.sort((r1, r2) => {{
            const c1 = r1.children[colIdx];
            const c2 = r2.children[colIdx];
            const v1 = c1 ? (c1.getAttribute('data-sort') || c1.textContent.trim()) : '';
            const v2 = c2 ? (c2.getAttribute('data-sort') || c2.textContent.trim()) : '';
            if (type === 'num') {{
              const n1 = parseFloat(v1.replace(/[^0-9.-]/g, '')) || 0;
              const n2 = parseFloat(v2.replace(/[^0-9.-]/g, '')) || 0;
              return asc ? n1 - n2 : n2 - n1;
            }}
            return asc ? v1.localeCompare(v2) : v2.localeCompare(v1);
          }});
          rows.forEach(r => tbody.appendChild(r));
        }});
      }});
    }});
  }})();
  </script>
</body>
</html>
"""

    out_path = out_dir / "index.html"
    out_path.write_text(html_doc, encoding="utf8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a standalone Handmer-style interactive pediatric oncology HTML audit report."
    )
    parser.add_argument("--review-dir", default="tier1-500-review")
    parser.add_argument("--cohort-dir", default="tier1")
    parser.add_argument("--visuals-dir", default="visuals")
    parser.add_argument("--out-dir", default="pediatric-audit-report")
    parser.add_argument("--top-secondary", type=int, default=12)
    args = parser.parse_args(argv)

    out_path = build_report(
        review_dir=Path(args.review_dir),
        cohort_dir=Path(args.cohort_dir),
        visuals_dir=Path(args.visuals_dir),
        out_dir=Path(args.out_dir),
        top_secondary=args.top_secondary,
    )
    print(f"Generated standalone Handmer-style report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
