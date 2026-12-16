import unittest

from pmc import media_path


class Media(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(
            media_path("s3://pmc-oa-opendata/PMC1.1/a.webp?md5=abc", "PMC1.1"),
            "PMC1.1/a.webp",
        )
        with self.assertRaises(ValueError):
            media_path("s3://pmc-oa-opendata/PMC1.1/../x", "PMC1.1")

    def test_version_fallback(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        from urllib.error import HTTPError

        from pmc import collect

        responses = [
            HTTPError("url", 404, "Missing", {}, None),
            b"<ListBucketResult><CommonPrefixes><Prefix>PMC1.2/</Prefix></CommonPrefixes></ListBucketResult>",
            json.dumps(
                {"license_code": "CC BY-NC", "is_pmc_openaccess": True}
            ).encode(),
        ]
        with patch("pmc.fetch", side_effect=responses):
            paper, rows = collect(Path("."), "1")
        self.assertEqual(paper["version_id"], "PMC1.2")
        self.assertEqual(paper["status"], "excluded license")
        self.assertFalse(rows)
