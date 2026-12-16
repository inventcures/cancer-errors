"""Recompute the pilot geometric hits and show point locations on figure A."""

import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from geometry import compare

root = Path("pilot-review")
cv2.setNumThreads(2)
for i, row in enumerate(json.loads((root / "matches.json").read_text()), 1):
    if row["method"] != "RootSIFT":
        continue
    with Image.open(row["b"]["file"]) as im:
        data = compare(row["a"]["file"], im.convert("L"))
    if not data:
        raise ValueError(i)
    print(i, data["inliers"], data["matrix"] == row["matrix"])
    (root / f"{i}-points.json").write_text(json.dumps(data))
    with Image.open(row["a"]["file"]) as im:
        preview = im.convert("RGB")
    scale = min(1, 600 / max(preview.size))
    preview.thumbnail((600, 600))
    draw = ImageDraw.Draw(preview)
    for x, y in data["points_a"]:
        draw.circle((x * scale, y * scale), 2, fill="magenta")
    preview.save(root / f"{i}-points.png")
