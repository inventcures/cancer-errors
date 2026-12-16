"""Offline unit tests for modal_app.py helpers and configuration."""

import json
import tempfile
import unittest
from pathlib import Path

import modal_app


class TestModalAppHelpers(unittest.TestCase):
    def test_app_and_volume_wiring(self):
        self.assertEqual(modal_app.app.name, "cancer-errors")
        self.assertEqual(modal_app.VOLUME_NAME, "cancer-errors-vol")
        self.assertEqual(modal_app.VOLUME_MOUNT, "/vol")
        self.assertIsNotNone(modal_app.download_paper_batch)
        self.assertIsNotNone(modal_app.extract_features_batch)
        self.assertIsNotNone(modal_app.screen_cohort)
        self.assertIsNotNone(modal_app.main)

    def test_chunk_list_and_choose_batch_size(self):
        self.assertEqual(modal_app.chunk_list([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]])
        self.assertEqual(modal_app.chunk_list([], 5), [])
        with self.assertRaises(ValueError):
            modal_app.chunk_list([1, 2], 0)

        self.assertEqual(modal_app.choose_batch_size(1), 1)
        self.assertGreaterEqual(modal_app.choose_batch_size(10, default_batch_size=12), 1)
        self.assertLessEqual(modal_app.choose_batch_size(10, default_batch_size=12), 5)
        self.assertEqual(modal_app.choose_batch_size(500, default_batch_size=12, max_containers=32), 16)

    def test_load_cohort_papers_with_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cohort.json"
            p.write_text(
                json.dumps(
                    [
                        {"pmcid": "PMC1001", "cited_by_count": 50, "priority_score": 10.0},
                        {"pmcid": "PMC1002", "cited_by_count": 200, "has_retraction": True},
                        {"pmcid": "PMC1003", "cited_by_count": 5},
                    ]
                ),
                encoding="utf-8",
            )
            papers = modal_app.load_cohort_papers(p, limit=2)
            self.assertEqual(len(papers), 2)
            self.assertEqual(papers[0]["pmcid"], "PMC1001")
            self.assertEqual(papers[1]["cited_by_count"], 200)
            self.assertTrue(papers[1]["has_retraction"])

    def test_dedupe_and_sort_candidates(self):
        rec_a = {
            "paper": "PMC1",
            "file": "/vol/corpora/c/PMC1.1/a.jpg",
            "sha256": "aaa",
            "cited_by_count": 100,
            "has_expression_of_concern": True,
            "priority_score": 80.0,
        }
        rec_b = {
            "paper": "PMC2",
            "file": "/vol/corpora/c/PMC2.1/b.jpg",
            "sha256": "bbb",
            "cited_by_count": 10,
        }
        rec_c = {
            "paper": "PMC3",
            "file": "/vol/corpora/c/PMC3.1/c.jpg",
            "sha256": "ccc",
            "cited_by_count": 5,
        }

        within = modal_app.make_candidate_row(
            rec_a, rec_a, "RootSIFT-copymove", 0.9, [0, 0, 50, 50], [60, 0, 110, 50], "affine", inliers=80
        )
        cross_low = modal_app.make_candidate_row(
            rec_b, rec_c, "RootSIFT", 0.7, [0, 0, 40, 40], [0, 0, 40, 40], "affine", inliers=15
        )
        cross_high = modal_app.make_candidate_row(
            rec_a, rec_b, "RootSIFT", 0.85, [0, 0, 40, 40], [0, 0, 40, 40], "affine", inliers=45
        )
        # Duplicate of cross_high
        cross_high_dup = modal_app.make_candidate_row(
            rec_a, rec_b, "RootSIFT", 0.85, [0, 0, 40, 40], [0, 0, 40, 40], "affine", inliers=45
        )

        sorted_rows = modal_app.dedupe_and_sort_candidates(
            [within, cross_low, cross_high, cross_high_dup]
        )
        self.assertEqual(len(sorted_rows), 3)
        self.assertEqual(sorted_rows[0]["id"], cross_high["id"])
        self.assertEqual(sorted_rows[1]["id"], cross_low["id"])
        self.assertEqual(sorted_rows[2]["id"], within["id"])
        self.assertEqual(sorted_rows[0]["status"], "pending")
        self.assertEqual(sorted_rows[0]["notes"], [])

    def test_pack_and_extract_results_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "results"
            (src / "evidence").mkdir(parents=True)
            (src / "index.html").write_text("<h1>OK</h1>", encoding="utf-8")
            (src / "matches.json").write_text("[]", encoding="utf-8")
            (src / "evidence" / "1-a.png").write_bytes(b"PNGDATA")

            bundle_path = src / "review_bundle.tar.gz"
            data = modal_app.pack_results_bundle(src, bundle_path)
            self.assertTrue(bundle_path.is_file())
            self.assertGreater(len(data), 0)

            dst = Path(tmp) / "extracted"
            modal_app.extract_results_bundle(data, dst)
            self.assertEqual((dst / "index.html").read_text(encoding="utf-8"), "<h1>OK</h1>")
            self.assertEqual((dst / "matches.json").read_text(encoding="utf-8"), "[]")
            self.assertEqual((dst / "evidence" / "1-a.png").read_bytes(), b"PNGDATA")
            self.assertFalse((dst / "review_bundle.tar.gz").exists())


if __name__ == "__main__":
    unittest.main()
