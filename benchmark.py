"""Small deterministic smoke benchmark, deliberately includes a hard crop."""

import json
import random
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

from audit import screen

folder = Path(sys.argv[1])
folder.mkdir(exist_ok=True, parents=True)
rng = random.Random(18)
records = []
expected = set()
for group in range(10):
    im = Image.frombytes("L", (192, 192), rng.randbytes(192**2))
    for label, view in [
        ("source", im),
        ("exact", im),
        ("mirror", ImageOps.mirror(im)),
        ("invert", ImageOps.invert(im)),
        ("crop", im.crop((13, 17, 158, 162))),
    ]:
        paper = f"{group}-{label}"
        path = folder / (paper + ".png")
        view.save(path)
        records.append({"file": str(path.resolve()), "paper": paper, "sha256": paper})
        if label != "source":
            expected.add((f"{group}-source", paper))
(folder / "manifest.json").write_text(
    json.dumps([{"file": Path(r["file"]).name, "paper": r["paper"]} for r in records])
)
start = time.monotonic()
rows = screen(records, "--sift" in sys.argv)
pairs = {(r["a"]["paper"], r["b"]["paper"]) for r in rows}
print("seconds", round(time.monotonic() - start, 2))
for label in ["exact", "mirror", "invert", "crop"]:
    print(label, sum(b.endswith(label) for a, b in pairs & expected), "/ 10")
print(
    "cross-group false positives",
    sum(a.split("-")[0] != b.split("-")[0] for a, b in pairs),
)
