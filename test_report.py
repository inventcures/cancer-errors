import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from report import export


class ReportTest(unittest.TestCase):
    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            file = out / "sample.png"
            Image.new("RGB", (30, 30), "red").save(file)
            side = {
                "file": str(file),
                "paper": "=bad",
                "caption": "<script>",
                "url": "javascript:test",
                "modality": "gel",
            }
            row = {
                "id": "one",
                "status": "pending",
                "notes": ["<script>"],
                "a": side,
                "b": side,
                "method": "exact",
                "score": 1,
                "box_a": [0, 0, 15, 12],
                "box_b": [5, 5, 20, 17],
                "transform": "identity",
            }
            export([row], out)
            html = (out / "index.html").read_text()
            self.assertNotIn("<script>", html)
            self.assertNotIn('href="javascript:', html)
            self.assertIn("&lt;script&gt;", html)
            self.assertEqual(json.loads((out / "matches.json").read_text()), [row])
            with (out / "matches.csv").open() as stream:
                self.assertEqual(next(csv.DictReader(stream))["paper_a"], "'=bad")
            with Image.open(out / "evidence/1-blend.png") as result:
                self.assertEqual(result.size, (15, 12))
