import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps


class Audit(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            noise = random.Random(8)
            a = Image.frombytes("L", (128, 128), noise.randbytes(16384))
            b = Image.frombytes("L", (128, 128), noise.randbytes(16384))
            c = b.copy()
            c.paste(b.crop((0, 0, 64, 64)), (64, 64))
            for i, im in enumerate([a, a, ImageOps.mirror(ImageOps.invert(a)), b, c]):
                im.save(d / f"{i}.png")
            m = d / "manifest.json"
            m.write_text(
                json.dumps([{"file": f"{i}.png", "paper": str(i)} for i in range(6)])
            )

            def run(*args):
                subprocess.run(
                    [sys.executable, "audit.py", str(m), str(d / "out"), *args],
                    check=True,
                )
                return json.loads((d / "out/matches.json").read_text())

            rows = run()
            pairs = {(r["a"]["paper"], r["b"]["paper"]) for r in rows}
            self.assertTrue({("0", "1"), ("0", "2"), ("4", "4")} <= pairs)
            self.assertNotIn(("0", "3"), pairs)
            reviewed = run("--review", rows[0]["id"], "explained", "shared control")
            self.assertEqual(reviewed[0]["status"], "explained")


class Replication(unittest.TestCase):
    def test_registered_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    "audit.py",
                    "replication/manifest.json",
                    tmp,
                    "--indexed",
                ],
                check=True,
            )
            (row,) = json.loads((Path(tmp) / "matches.json").read_text())
            self.assertGreater(row["inliers"], 40)
            self.assertEqual(len(row["points_a"]), row["inliers"])
            self.assertEqual(len(row["points_b"]), row["inliers"])
            self.assertIn(
                "Registered affine blend", (Path(tmp) / "index.html").read_text()
            )
