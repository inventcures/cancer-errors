import tempfile
import unittest
from pathlib import Path

from trail import record, verify


class Trail(unittest.TestCase):
    def test_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "figure"
            f.write_bytes(b"original")
            log = root / "log"
            record(log, "capture", [f], {})
            f.write_bytes(b"changed")
            tip = record(log, "update", [f], {})
            self.assertEqual(verify(log), tip)
            next((log / "objects").iterdir()).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                verify(log)
