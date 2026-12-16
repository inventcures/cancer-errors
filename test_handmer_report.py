"""Unit tests for triage.py and build_handmer_report.py."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from build_handmer_report import build_report
from triage import classify_candidate, triage_review_dir


def _make_rec(
    paper: str,
    file_name: str,
    *,
    title: str = "Pediatric Tumor Study",
    caption: str = "Representative microscopy panel.",
    cites: int = 50,
    has_correction: bool = False,
    has_eoc: bool = False,
) -> dict:
    return {
        "paper": paper,
        "file": f"/data/{paper}/{file_name}",
        "title": title,
        "caption": caption,
        "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{paper}/",
        "doi": f"10.1000/{paper.lower()}",
        "journal": "Pediatric Oncology Journal",
        "publication_year": 2024,
        "cited_by_count": cites,
        "has_correction": has_correction,
        "has_expression_of_concern": has_eoc,
        "has_retraction": False,
        "retracted": False,
    }


def _make_match(
    cid: str,
    a: dict,
    b: dict,
    *,
    method: str = "RootSIFT",
    variant: str | None = "identity",
    transform: str = "affine",
    inliers: int = 40,
    score: float = 0.85,
) -> dict:
    return {
        "id": cid,
        "a": a,
        "b": b,
        "method": method,
        "variant": variant,
        "transform": transform,
        "inliers": inliers,
        "score": score,
        "box_a": [0, 0, 100, 100],
        "box_b": [0, 0, 100, 100],
        "status": "pending",
        "notes": "",
    }


class TestTriage(unittest.TestCase):
    def test_cross_paper_attributed_and_unattributed(self) -> None:
        m_attr = _make_match(
            "cp1",
            _make_rec("PMC100", "fig1.jpg", cites=90),
            _make_rec(
                "PMC200",
                "fig9.jpg",
                title="Rhabdomyosarcoma: Current Therapy and Challenges",
                caption="Fluorescence microscopy. Reprinted from [403].",
                cites=120,
            ),
            inliers=500,
        )
        m_unattr = _make_match(
            "cp2",
            _make_rec("PMC101", "fig2.jpg", cites=40),
            _make_rec("PMC202", "fig3.jpg", cites=60),
            inliers=120,
        )
        c1 = classify_candidate(m_attr, 1)
        c2 = classify_candidate(m_unattr, 2)
        self.assertEqual(c1["bucket"], "cross_paper")
        self.assertTrue(c1["attribution_detected"])
        self.assertTrue(c1["review_article_detected"])
        self.assertEqual(c2["bucket"], "cross_paper")
        self.assertFalse(c2["attribution_detected"])

    def test_publisher_duplicates(self) -> None:
        oc_pb = _make_match(
            "dup1",
            _make_rec("PMC300", "KAUP_A_1886839_F0004_OC.jpg"),
            _make_rec("PMC300", "KAUP_A_1886839_F0004_PB.jpg"),
        )
        exact = _make_match(
            "dup2",
            _make_rec("PMC301", "i001.jpg"),
            _make_rec("PMC301", "i004.jpg"),
            method="exact-sha256",
            variant=None,
        )
        ga = _make_match(
            "dup3",
            _make_rec("PMC302", "fx1.jpg"),
            _make_rec("PMC302", "gr5.jpg"),
        )
        self.assertEqual(classify_candidate(oc_pb, 1)["bucket"], "publisher_duplicate")
        self.assertEqual(classify_candidate(exact, 2)["bucket"], "publisher_duplicate")
        self.assertEqual(classify_candidate(ga, 3)["bucket"], "publisher_duplicate")

    def test_same_paper_and_copymove_buckets(self) -> None:
        cf = _make_match(
            "cf1",
            _make_rec("PMC400", "fig1.jpg"),
            _make_rec("PMC400", "fig3.jpg"),
            variant="mirror",
        )
        cm_t = _make_match(
            "cmt1",
            _make_rec("PMC401", "fig2.jpg"),
            _make_rec("PMC401", "fig2.jpg"),
            method="RootSIFT-copymove",
            variant="invert",
        )
        cm_i = _make_match(
            "cmi1",
            _make_rec("PMC402", "fig4.jpg"),
            _make_rec("PMC402", "fig4.jpg"),
            method="RootSIFT-copymove",
            variant="identity",
        )
        self.assertEqual(classify_candidate(cf, 1)["bucket"], "cross_figure_same_paper")
        self.assertEqual(
            classify_candidate(cm_t, 2)["bucket"], "within_figure_copymove_transformed"
        )
        self.assertEqual(
            classify_candidate(cm_i, 3)["bucket"], "within_figure_copymove_identity"
        )


class TestBuildHandmerReport(unittest.TestCase):
    def test_end_to_end_synthetic_report_and_xss_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review_dir = root / "review"
            ev_dir = review_dir / "evidence"
            cohort_dir = root / "cohort"
            visuals_dir = root / "visuals"
            out_dir = root / "out"
            ev_dir.mkdir(parents=True)
            cohort_dir.mkdir(parents=True)
            visuals_dir.mkdir(parents=True)

            matches = [
                _make_match(
                    "cand_cp",
                    _make_rec("PMC100", "fig1.jpg", title="<script>alert(1)</script> Neuroblastoma"),
                    _make_rec("PMC200", "fig2.jpg", caption="Reprinted from [12].", has_correction=True),
                    inliers=300,
                ),
                _make_match(
                    "cand_cmt",
                    _make_rec("PMC300", "fig3.jpg"),
                    _make_rec("PMC300", "fig3.jpg"),
                    method="RootSIFT-copymove",
                    variant="mirror",
                    inliers=35,
                ),
                _make_match(
                    "cand_cf",
                    _make_rec("PMC400", "fig1.jpg"),
                    _make_rec("PMC400", "fig4.jpg"),
                    inliers=80,
                ),
                _make_match(
                    "cand_dup",
                    _make_rec("PMC500", "F001_OC.jpg"),
                    _make_rec("PMC500", "F001_PB.jpg"),
                    inliers=900,
                ),
            ]
            (review_dir / "matches.json").write_text(json.dumps(matches), encoding="utf8")
            (review_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "images_total": 100,
                        "feature_stats": {"photo_passed": 88},
                        "pairs_verified": 450,
                        "timings_sec": {"total": 42.5},
                    }
                ),
                encoding="utf8",
            )

            # Create tiny PNG crops for all 4 matches
            for idx in range(1, 5):
                for suffix in ("a", "b", "blend"):
                    Image.new("RGB", (24, 24), (idx * 40, 120, 180)).save(
                        ev_dir / f"{idx}-{suffix}.png"
                    )

            # Create synthetic SVGs
            for stem in (
                "01_pediatric_cancer_coverage",
                "02_forensics_benchmark",
                "03_top_pi_clusters",
                "04_modal_tier1_funnel",
            ):
                (visuals_dir / f"{stem}.svg").write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>',
                    encoding="utf8",
                )

            (cohort_dir / "tier1_summary.json").write_text(
                json.dumps(
                    {
                        "total_papers": 2704,
                        "top_pis_selected": 100,
                        "cancer_type_counts": {"neuroblastoma": 185, "dipg_dmg": 112},
                        "top_pis": [
                            {
                                "id": "A123",
                                "name": "Test PI",
                                "seed_citations": 1500,
                                "seed_papers": 8,
                            }
                        ],
                    }
                ),
                encoding="utf8",
            )
            (cohort_dir / "tier1_500.json").write_text(
                json.dumps(
                    [
                        {
                            "pmcid": "PMC200",
                            "doi": "10.1000/pmc200",
                            "title": "Corrected Pediatric Study",
                            "journal": "J Clin Oncol",
                            "publication_year": 2023,
                            "cited_by_count": 120,
                            "cancer_types": ["neuroblastoma"],
                            "pi_clusters": [{"id": "A123", "name": "Test PI"}],
                            "has_correction": True,
                            "has_expression_of_concern": False,
                            "has_retraction": False,
                        }
                    ]
                ),
                encoding="utf8",
            )

            head_file = root / "HEAD"
            head_file.write_text("deadbeef" * 8 + "\n", encoding="utf8")
            gov_log = root / "GOVERNANCE_LOG.md"
            gov_log.write_text("# Governance Log\n", encoding="utf8")

            triaged = triage_review_dir(review_dir)
            self.assertEqual(triaged["counts"]["publisher_duplicate"], 1)
            self.assertEqual(triaged["counts"]["actionable_total"], 3)

            index_path = build_report(
                review_dir=review_dir,
                cohort_dir=cohort_dir,
                visuals_dir=visuals_dir,
                out_dir=out_dir,
                governance_head_path=head_file,
                governance_log_path=gov_log,
            )
            html_text = index_path.read_text(encoding="utf8")

            # XSS safety: raw <script>alert(1)</script> must be escaped
            self.assertNotIn("<script>alert(1)</script>", html_text)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_text)

            # Required editorial & interactive elements
            self.assertIn("Scientific Integrity Standard", html_text)
            self.assertIn("Casey Handmer", html_text)
            self.assertIn("CHandmer/figure-screen", html_text)
            self.assertIn("Saloni Dattani", html_text)
            self.assertIn("deadbeef" * 8, html_text)
            self.assertIn('data-action="flicker"', html_text)
            self.assertIn("data-slider", html_text)

            # Zero broken local links
            refs = re.findall(r'(?:src|href)="([^"]+)"', html_text)
            local_refs = [
                r for r in refs if not r.startswith(("http://", "https://", "#", "mailto:"))
            ]
            self.assertGreater(len(local_refs), 0)
            for ref in local_refs:
                self.assertTrue(
                    (out_dir / ref).exists(), f"Broken local reference: {ref}"
                )

    def test_generated_pediatric_audit_report_has_no_broken_links(self) -> None:
        report_dir = Path(__file__).resolve().parent / "pediatric-audit-report"
        index_path = report_dir / "index.html"
        if not index_path.exists():
            self.skipTest("pediatric-audit-report/index.html not generated yet")
        html_text = index_path.read_text(encoding="utf8")
        refs = re.findall(r'(?:src|href)="([^"]+)"', html_text)
        local_refs = [
            r for r in refs if not r.startswith(("http://", "https://", "#", "mailto:"))
        ]
        self.assertGreater(len(local_refs), 20)
        for ref in local_refs:
            self.assertTrue(
                (report_dir / ref).exists(), f"Broken local reference in report: {ref}"
            )


if __name__ == "__main__":
    unittest.main()
