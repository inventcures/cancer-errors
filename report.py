"""Local evidence viewer and portable tabular exports."""

import csv
import json
from html import escape
from pathlib import Path

from PIL import Image, ImageOps

PROMPTS = {
    "image": "Compare the original regions. Describe corresponding structures, differences, and transformations. Check the proposed alignment.",
    "scientific": "Quote both captions and identify the samples, treatments and claims they describe. List missing evidence.",
    "skeptical": "Check disclosed controls, shared material, prior versions and corrections. Give plausible alternative explanations and unresolved questions.",
}
FIELDS = ("id", "status", "method", "score", "transform", "notes", "box_a", "box_b")
SOURCES = ("paper", "file", "caption", "url", "modality")


def cell(value):
    text = json.dumps(value) if isinstance(value, (list, dict)) else str(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def h(value):
    return escape(str(value))


def evidence(row, out, index):
    crops = []
    for key in ("a", "b"):
        source = row[key]
        box = row["box_" + key]
        path = Path(source["file"]).resolve()
        url = str(source.get("url", ""))
        yield f"<h3>{key.upper()} · {h(source['paper'])}</h3>"
        if url.startswith(("https://", "http://")):
            yield f'<a href="{h(url)}">Publication</a>'
        yield f"<p>{h(source.get('modality', ''))} {h(source.get('caption', ''))}</p>"
        yield f"<p>Pixel bounds {h(box)}</p>"
        name = f"evidence/{index}-{key}.png"
        with Image.open(path) as image:
            crop = image.crop(box).convert("RGB")
            crops.append(crop)
            crop.save(out / name)
            image.thumbnail((480, 480))
            image.convert("RGB").save(out / f"evidence/{index}-{key}-preview.png")
        yield (
            f'<a href="{h(path.as_uri())}"><img loading="lazy" alt="Open original {key}" '
            f'src="evidence/{index}-{key}-preview.png"></a> '
            f'<a href="{name}"><img loading="lazy" alt="Crop {key}" width="320" src="{name}"></a>'
        )
    a, b = crops
    transform = row["transform"]
    if transform in ("mirror", "mirror-invert"):
        b = ImageOps.mirror(b)
    if transform in ("invert", "mirror-invert"):
        b = ImageOps.invert(b)
    label = (
        "Approximate blend"
        if transform in ("identity", "mirror", "invert", "mirror-invert")
        else "Unregistered blend"
    )
    if transform == "affine":
        import cv2
        import numpy as np

        with Image.open(row["b"]["file"]) as source:
            original = source.convert("RGB")
        if row["variant"].startswith("mirror"):
            original = ImageOps.mirror(original)
        if "invert" in row["variant"]:
            original = ImageOps.invert(original)
        matrix = np.array(row["matrix"], dtype=float)
        matrix[:, 2] -= row["box_a"][:2]
        b = Image.fromarray(cv2.warpAffine(np.asarray(original), matrix, a.size))
        label = "Registered affine blend"
    name = f"evidence/{index}-blend.png"
    Image.blend(a, b.resize(a.size), 0.5).save(out / name)
    yield f'<p>{label}</p><a href="{name}"><img loading="lazy" width="320" alt="Blend" src="{name}"></a>'


def export(rows, out):
    rows = list(rows)
    (out / "evidence").mkdir(exist_ok=True)
    (out / "matches.json").write_text(
        json.dumps(rows, indent=2, default=str), encoding="utf8"
    )
    (out / "prompts-v1.json").write_text(json.dumps(PROMPTS, indent=2), encoding="utf8")
    with (out / "matches.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*FIELDS, *(f"{field}_{k}" for k in "ab" for field in SOURCES)])
        for row in rows:
            writer.writerow(
                [
                    *(cell(row[f]) for f in FIELDS),
                    *(cell(row[k].get(f, "")) for k in "ab" for f in SOURCES),
                ]
            )
    with (out / "index.html").open("w", encoding="utf8") as stream:
        stream.write(
            '<!doctype html><meta charset="utf-8"><title>Figure review</title>'
        )
        stream.write(f"<h1>Figure review · {len(rows)} candidates</h1>")
        stream.write(
            "<p>Overlap alone cannot establish intent. Click previews for local originals.</p>"
        )
        stream.write("<details><summary>Review prompts v1</summary>")
        for role, prompt in PROMPTS.items():
            stream.write(f"<p><strong>{role}</strong> {prompt}</p>")
        stream.write("</details>")
        for index, row in enumerate(rows, 1):
            stream.write(f"<hr><h2>{h(row['id'])} · {h(row['status'])}</h2>")
            stream.write(
                f"<p>{h(row['method'])} · score {h(row['score'])} · {h(row['transform'])}</p>"
            )
            stream.write(f"<p>Review history {h(row['notes'])}</p>")
            try:
                for fragment in evidence(row, out, index):
                    stream.write(fragment)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                stream.write(f"<p>Preview unavailable. {h(exc)}</p>")
