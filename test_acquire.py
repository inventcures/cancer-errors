import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import acquire


class Acquisition(unittest.TestCase):
    def test_manifest_and_resume(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("../fig.jpg", b"\xff\xd8\xfftest")
        article = {"pmcid": "PMC1", "isOpenAccess": "Y", "license": "cc by", "doi": "a"}
        records = [article, {"doi": "a"}, {"pmcid": "PMC2"}]
        calls = []

        def get(url):
            calls.append(url)
            if "search?" in url:
                return json.dumps({"resultList": {"result": records}}).encode()
            if "fullTextXML" in url:
                return b'<article><fig><caption>Western blot</caption><graphic href="fig.jpg"/></fig></article>'
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for _ in range(2):
                acquire.main([folder], get)
            (row,) = json.loads((out / "manifest.json").read_text())
            self.assertEqual(row["caption"], "Western blot")
            self.assertEqual(row["paper"], "PMC1")
            self.assertTrue((out / row["file"]).resolve().is_relative_to(out))
            self.assertEqual(sum("supplementaryFiles" in url for url in calls), 1)
            self.assertEqual(len(json.loads((out / "papers.json").read_text())), 2)
