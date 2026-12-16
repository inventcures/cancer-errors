"""Draw a reproducible review sample and build a compact contact sheet."""

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def generate(root):
    matches = json.loads((root / "matches.json").read_text())
    seed = "195bd12b39ef13fd9d6f4e6496ffbb71acd5b8f120730dcde33902a77c1c78d8"

    def key(pair):
        return hashlib.sha256((seed + pair[1]["id"]).encode()).digest()

    chosen = sorted(enumerate(matches, 1), key=key)[:20]
    sample = [
        {
            "index": n,
            "id": row["id"],
            "method": row["method"],
            "cross_paper": row["a"]["paper"] != row["b"]["paper"],
        }
        for n, row in chosen
    ]
    (root / "sample.json").write_text(
        json.dumps({"seed": seed, "sample": sample}, indent=2)
    )
    if not chosen:
        return
    sheet = Image.new("RGB", (900, 120 * ((len(chosen) + 1) // 2)), "white")
    draw = ImageDraw.Draw(sheet)
    for pos, (n, row) in enumerate(chosen):
        x, y = 450 * (pos % 2), 120 * (pos // 2)
        draw.text(
            (x, y),
            f"{n} {row['method']} {row['a']['paper']} {row['b']['paper']}",
            fill="black",
        )
        for j, side in enumerate(["a", "b", "blend"]):
            with Image.open(root / "evidence" / f"{n}-{side}.png") as im:
                im.thumbnail((145, 100))
                sheet.paste(im, (x + 150 * j, y + 17))
    sheet.save(root / "sample.png")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
