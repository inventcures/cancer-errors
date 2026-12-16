"""Unit tests for modality fix, pmc upgrades, discover.py, and enrich.py."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import acquire
import discover
import enrich
import pmc


class ModalityTests(unittest.TestCase):
    def test_no_graph_substring_false_positives(self):
        for caption in (
            "MIBG scintigraphy of metastatic neuroblastoma",
            "Cerebral angiography showing tumor vascularity",
            "Chest radiography at diagnosis",
            "Computed tomography of abdominal mass",
            "Ultrasonography of renal lesion",
            "Liquid chromatography mass spectrometry profile",
        ):
            self.assertEqual(acquire.modality(caption), "unknown", caption)

    def test_clean_oncology_modalities(self):
        cases = [
            ("Western blot analysis of MYCN and beta-actin", "western_blot"),
            ("Immunoblot of cleaved caspase-3", "western_blot"),
            ("Flow cytometry Annexin V apoptosis assay", "flow_cytometry"),
            ("Immunofluorescence microscopy of Ki-67 staining", "microscopy_ihc"),
            ("H&E histology of medulloblastoma tissue", "microscopy_ihc"),
            ("Subcutaneous xenograft tumor photographs in nude mice", "xenograft_photo"),
            ("Agarose gel electrophoresis of RT-PCR products", "gel"),
            ("Kaplan-Meier survival curve and bar graph", "plot_schematic"),
            ("Representative western blot and bar graph quantification", "western_blot"),
            ("", "unknown"),
            (None, "unknown"),
        ]
        for caption, expected in cases:
            self.assertEqual(acquire.modality(caption), expected, caption)


class PmcUpgradeTests(unittest.TestCase):
    def _make_pmc_responses(self, pmcid="PMC100", license_code="CC BY-NC", is_oa=True):
        xml_bytes = (
            b'<article><fig><caption>Western blot of MYCN</caption>'
            b'<graphic xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="fig1.jpg"/>'
            b"</fig></article>"
        )
        img_bytes = b"\xff\xd8\xff\xe0fakejpeg"
        xml_md5 = hashlib.md5(xml_bytes).hexdigest()
        img_md5 = hashlib.md5(img_bytes).hexdigest()
        version = f"{pmcid}.1"
        meta = {
            "pmcid": pmcid,
            "title": "Neuroblastoma study",
            "doi": "10.1000/nb.1",
            "license_code": license_code,
            "is_pmc_openaccess": is_oa,
            "is_retracted": False,
            "xml_url": f"s3://pmc-oa-opendata/{version}/{version}.xml?md5={xml_md5}",
            "media_urls": [
                f"s3://pmc-oa-opendata/{version}/fig1.jpg?md5={img_md5}",
            ],
        }
        return {
            f"{pmc.BASE}{version}/{version}.json": json.dumps(meta).encode(),
            f"{pmc.BASE}{version}/{version}.xml": xml_bytes,
            f"{pmc.BASE}{version}/fig1.jpg": img_bytes,
        }

    def test_license_policy_allow_nc_and_commercial_only(self):
        for lic in ("CC BY-NC", "CC BY-NC-ND", "CC BY-NC-SA", "CC BY-ND"):
            responses = self._make_pmc_responses("PMC100", license_code=lic)
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                with patch("pmc.fetch", side_effect=lambda url, r=responses: r[url]):
                    paper_comm, rows_comm = pmc.collect(out, "PMC100", allow_nc=False)
                self.assertEqual(paper_comm["status"], "excluded license")
                self.assertEqual(rows_comm, [])

                with patch("pmc.fetch", side_effect=lambda url, r=responses: r[url]):
                    paper_nc, rows_nc = pmc.collect(out, "PMC100", allow_nc=True)
                self.assertEqual(paper_nc["status"], "downloaded")
                self.assertEqual(len(rows_nc), 1)
                self.assertEqual(rows_nc[0]["license"], lic)
                self.assertEqual(rows_nc[0]["modality"], "western_blot")

        # Non-OA is always excluded even when allow_nc=True
        non_oa = self._make_pmc_responses("PMC101", license_code="CC BY", is_oa=False)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("pmc.fetch", side_effect=lambda url: non_oa[url]):
                paper, rows = pmc.collect(Path(tmp), "PMC101", allow_nc=True)
            self.assertEqual(paper["status"], "excluded license")
            self.assertEqual(rows, [])

    def test_pmcids_file_json_preserves_metadata_and_skips_refetch(self):
        responses = self._make_pmc_responses("PMC200", license_code="CC BY-NC-ND")
        calls = []

        def fake_fetch(url):
            calls.append(url)
            return responses[url]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort_path = root / "tier1_cohort.json"
            cohort_path.write_text(
                json.dumps(
                    [
                        {
                            "pmcid": "PMC200",
                            "cited_by_count": 420,
                            "publication_year": 2022,
                            "cancer_types": ["neuroblastoma"],
                            "pediatric_class": "pediatric_preclinical",
                            "pi_clusters": [{"id": "A1", "name": "Dr. Jane Doe"}],
                            "has_correction": True,
                            "pubpeer_url": "https://pubpeer.com/search?q=10.1000%2Fnb.1",
                            "priority_score": 88.5,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            out_dir = root / "out"
            with patch("pmc.fetch", side_effect=fake_fetch):
                pmc.main([str(out_dir), "--pmcids-file", str(cohort_path), "--workers", "2"])

            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(len(manifest), 1)
            row = manifest[0]
            self.assertEqual(row["paper"], "PMC200")
            self.assertEqual(row["cited_by_count"], 420)
            self.assertEqual(row["cancer_types"], ["neuroblastoma"])
            self.assertEqual(row["pediatric_class"], "pediatric_preclinical")
            self.assertEqual(row["pi_clusters"], [{"id": "A1", "name": "Dr. Jane Doe"}])
            self.assertTrue(row["has_correction"])
            self.assertEqual(row["priority_score"], 88.5)
            first_run_calls = len(calls)
            self.assertGreater(first_run_calls, 0)

            # Second run should verify locally and skip S3 re-fetch completely
            calls.clear()
            with patch("pmc.fetch", side_effect=fake_fetch):
                pmc.main([str(out_dir), "--pmcids-file", str(cohort_path), "--workers", "2"])
            self.assertEqual(len(calls), 0)

    def test_load_pmcids_plain_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "ids.txt"
            txt.write_text("# comment\nPMC123\n456\nPMC123\n\n", encoding="utf-8")
            loaded = pmc.load_pmcids_file(txt)
            self.assertEqual(loaded, [(123, None), (456, None)])

    def test_esearch_pagination(self):
        pages = [
            json.dumps({"esearchresult": {"count": "1500", "idlist": [str(i) for i in range(1, 1001)]}}).encode(),
            json.dumps({"esearchresult": {"count": "1500", "idlist": [str(i) for i in range(1001, 1201)]}}).encode(),
        ]
        with patch("pmc.fetch", side_effect=pages) as mock_fetch:
            res = pmc.esearch_pmc("neuroblastoma[Title]", retmax=1200)
        self.assertEqual(len(res["idlist"]), 1200)
        self.assertEqual(mock_fetch.call_count, 2)


class DiscoverTests(unittest.TestCase):
    def test_reconstruct_abstract(self):
        inv = {"MYCN": [0], "drives": [1], "neuroblastoma": [2, 5], "in": [3], "pediatric": [4]}
        self.assertEqual(
            discover.reconstruct_abstract(inv),
            "MYCN drives neuroblastoma in pediatric neuroblastoma",
        )

    def test_classify_pediatric_work(self):
        preclin = {
            "title": "MYCN knockdown inhibits neuroblastoma xenograft tumor growth",
            "abstract_inverted_index": {
                "Western": [0], "blot": [1], "and": [2], "immunofluorescence": [3],
                "in": [4], "nude": [5], "mice": [6], "cell": [7], "lines": [8],
            },
            "concepts": [],
            "topics": [],
            "mesh": [],
        }
        cls, img = discover.classify_pediatric_work(preclin)
        self.assertEqual(cls, "pediatric_preclinical")
        self.assertTrue(img)

        clinical = {
            "title": "Phase II clinical trial of chemotherapy in children with medulloblastoma",
            "abstract_inverted_index": {
                "Overall": [0], "survival": [1], "and": [2], "event-free": [3],
                "survival": [4], "in": [5], "pediatric": [6], "patients": [7],
            },
            "concepts": [],
            "topics": [],
            "mesh": [{"descriptor_name": "Child"}],
        }
        cls, img = discover.classify_pediatric_work(clinical)
        self.assertEqual(cls, "pediatric_clinical")
        self.assertFalse(img)

        mixed = {
            "title": "Genomic landscape of pediatric and adult osteosarcoma",
            "abstract_inverted_index": {"Children": [0], "and": [1], "adults": [2]},
            "concepts": [],
            "topics": [],
            "mesh": [],
        }
        cls, _ = discover.classify_pediatric_work(mixed)
        self.assertEqual(cls, "mixed_age")

        adult = {
            "title": "Immune checkpoint blockade in adult non-small cell lung cancer",
            "abstract_inverted_index": {"Elderly": [0], "NSCLC": [1], "patients": [2]},
            "concepts": [],
            "topics": [],
            "mesh": [{"descriptor_name": "Adult"}],
        }
        cls, _ = discover.classify_pediatric_work(adult)
        self.assertEqual(cls, "adult_only")

    def test_handmer_funnel_mocked(self):
        def make_work(pmc_num, title, citations, senior_id, senior_name, extra_abstract=None):
            return {
                "id": f"https://openalex.org/W{pmc_num}",
                "doi": f"https://doi.org/10.1000/w{pmc_num}",
                "ids": {"pmcid": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmc_num}"},
                "title": title,
                "publication_year": 2021,
                "cited_by_count": citations,
                "primary_location": {"source": {"display_name": "Cancer Research"}},
                "authorships": [
                    {
                        "author_position": "first",
                        "author": {"id": "https://openalex.org/A_FIRST", "display_name": "First Author"},
                    },
                    {
                        "author_position": "last",
                        "author": {"id": f"https://openalex.org/{senior_id}", "display_name": senior_name},
                    },
                ],
                "abstract_inverted_index": extra_abstract or {"Western": [0], "blot": [1], "xenograft": [2]},
                "concepts": [],
                "topics": [],
                "mesh": [],
            }

        seed_nb = make_work(5001, "MYCN in neuroblastoma xenografts", 300, "A_PI1", "Dr. Senior One")
        seed_dipg = make_work(5002, "H3K27M in DIPG pediatric glioma", 200, "A_PI2", "Dr. Senior Two")
        pi1_extra = make_work(5003, "Second neuroblastoma lab paper", 50, "A_PI1", "Dr. Senior One")

        def fake_opener(req):
            url = req.full_url
            if "neuroblastoma" in url:
                return json.dumps({"meta": {"next_cursor": None}, "results": [seed_nb]}).encode()
            if "DIPG" in url:
                return json.dumps({"meta": {"next_cursor": None}, "results": [seed_dipg]}).encode()
            if "authorships.author.id%3AA_PI1" in url:
                return json.dumps({"meta": {"next_cursor": None}, "results": [seed_nb, pi1_extra]}).encode()
            return json.dumps({"meta": {"next_cursor": None}, "results": []}).encode()

        client = discover.OpenAlexClient(min_interval=0, opener=fake_opener, sleep_fn=lambda _: None)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tier1"
            summary = discover.main(
                ["--out", str(out_dir), "--top-papers", "11", "--top-pis", "1", "--max-per-pi", "5"],
                client=client,
            )
            self.assertEqual(summary["total_papers"], 3)
            self.assertEqual(summary["top_pis_selected"], 1)
            cohort = json.loads((out_dir / "tier1_cohort.json").read_text())
            by_pmc = {r["pmcid"]: r for r in cohort}
            self.assertIn("PMC5001", by_pmc)
            self.assertIn("PMC5002", by_pmc)
            self.assertIn("PMC5003", by_pmc)
            self.assertEqual(by_pmc["PMC5003"]["pi_clusters"], [{"id": "A_PI1", "name": "Dr. Senior One"}])
            self.assertEqual(by_pmc["PMC5001"]["source_steps"], ["pi_expansion", "top_papers"])
            self.assertEqual(by_pmc["PMC5001"]["pediatric_class"], "pediatric_preclinical")
            self.assertTrue(by_pmc["PMC5001"]["has_experimental_imaging_likely"])

    def test_retry_on_429_and_dry_run(self):
        attempts = {"n": 0}

        def flaky_opener(req):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, None)
            return json.dumps({"meta": {"next_cursor": None}, "results": []}).encode()

        client = discover.OpenAlexClient(min_interval=0, opener=flaky_opener, sleep_fn=lambda _: None)
        data = client.get_json("https://api.openalex.org/works?filter=test")
        self.assertEqual(data["results"], [])
        self.assertEqual(attempts["n"], 2)

        plan = discover.main(["--dry-run", "--top-papers", "22"])
        self.assertTrue(plan["dry_run"])
        self.assertEqual(len(plan["queries"]), 11)


class EnrichTests(unittest.TestCase):
    def test_crossref_parsing_and_pubpeer_fallback_and_cache(self):
        calls = []

        def fake_opener(req):
            url = req.full_url
            calls.append(url)
            if "api.crossref.org" in url and "10.1000%2Fretracted" in url:
                return json.dumps(
                    {
                        "message": {
                            "is-referenced-by-count": 150,
                            "update-to": [
                                {
                                    "type": "correction",
                                    "label": "Correction to Figure 3 Western blot duplication",
                                    "DOI": "10.1000/corr1",
                                }
                            ],
                            "relation": {
                                "is-retracted-by": [{"id": "10.1000/ret1", "id-type": "doi"}]
                            },
                        }
                    }
                ).encode()
            if "api.crossref.org" in url and "10.1000%2Fclean" in url:
                return json.dumps({"message": {"is-referenced-by-count": 10}}).encode()
            if "pubpeer.com" in url and "10.1000%2Fretracted" in url:
                return json.dumps(
                    {
                        "publications": [
                            {"total_comments": 4, "url": "https://pubpeer.com/publications/ABC123"}
                        ]
                    }
                ).encode()
            if "pubpeer.com" in url and "10.1000%2Fclean" in url:
                raise HTTPError(url, 429, "Rate Limited", {}, None)
            raise AssertionError(f"Unexpected URL: {url}")

        cohort = [
            {
                "pmcid": "PMC10",
                "doi": "10.1000/clean",
                "title": "Adult lung cancer study",
                "cited_by_count": 5,
                "pediatric_class": "adult_only",
                "has_experimental_imaging_likely": False,
                "pi_clusters": [],
            },
            {
                "pmcid": "PMC20",
                "doi": "10.1000/retracted",
                "title": "Neuroblastoma xenograft blot study",
                "cited_by_count": 120,
                "pediatric_class": "pediatric_preclinical",
                "has_experimental_imaging_likely": True,
                "pi_clusters": [{"id": "A1", "name": "PI 1"}],
            },
        ]

        client = enrich.HttpClient(min_interval=0, max_retries=1, opener=fake_opener, sleep_fn=lambda _: None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort_file = root / "tier1_cohort.json"
            cohort_file.write_text(json.dumps(cohort), encoding="utf-8")
            out_file = root / "tier1_enriched.json"
            cache_file = root / "cache.sqlite"

            enriched = enrich.main(
                [str(cohort_file), "--out", str(out_file), "--cache", str(cache_file), "--workers", "1"],
                client=client,
            )
            # High-risk preclinical paper must rank first
            self.assertEqual(enriched[0]["pmcid"], "PMC20")
            self.assertTrue(enriched[0]["has_retraction"])
            self.assertTrue(enriched[0]["has_correction"])
            self.assertTrue(enriched[0]["correction_mentions_figure"])
            self.assertEqual(enriched[0]["crossref_cited_by_count"], 150)
            self.assertEqual(enriched[0]["pubpeer_comments"], 4)
            self.assertEqual(enriched[0]["pubpeer_url"], "https://pubpeer.com/publications/ABC123")

            # Clean paper gracefully handles PubPeer 429
            self.assertEqual(enriched[1]["pmcid"], "PMC10")
            self.assertFalse(enriched[1]["has_retraction"])
            self.assertEqual(enriched[1]["pubpeer_status"], "unavailable")
            self.assertIn("pubpeer.com/search?q=10.1000", enriched[1]["pubpeer_url"])
            self.assertGreater(enriched[0]["priority_score"], enriched[1]["priority_score"])

            # Re-running with --skip-pubpeer should hit Crossref SQLite cache with 0 HTTP calls
            calls.clear()
            enrich.main(
                [
                    str(cohort_file),
                    "--out",
                    str(out_file),
                    "--cache",
                    str(cache_file),
                    "--skip-pubpeer",
                    "--workers",
                    "1",
                ],
                client=client,
            )
            self.assertEqual(len(calls), 0)


if __name__ == "__main__":
    unittest.main()
