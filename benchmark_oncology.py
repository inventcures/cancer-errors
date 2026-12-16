"""Deterministic oncology image forensics benchmark.

Evaluates:
1. Real positive control: replication/manifest.json (Lukiw 2018 vs 2019).
2. Synthetic oncology positives across Western blot and IHC/fluorescence microscopy:
   - Exact sub-panel crop
   - Horizontal mirror
   - Contrast invert
   - Mirror + invert
   - Rotation (12 degrees)
   - Scale (0.82x) + brightness/contrast shift
   - JPEG quality-60 recompression
   - Within-figure copy-move (shifted blot lane & mirrored microscopy region)
3. Negative controls (target: 0 false positives):
   - Pure bar charts with axes, error bars, and tick labels
   - Kaplan-Meier step curves with legends
   - Multi-panel composite figures sharing identical axes, scale bars, and BioRender-like icons
     but containing different biological blot/microscopy textures.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from audit import digest, screen


# ---------------------------------------------------------------------------
# Realistic synthetic oncology image generators
# ---------------------------------------------------------------------------


def make_western_blot(rng: np.random.Generator, h: int = 320, w: int = 440) -> np.ndarray:
    """Synthesize a realistic Western blot (Gaussian-blurred dark bands on noisy gel)."""
    # Uneven ECL film / gel illumination background
    coarse = rng.normal(218.0, 14.0, size=(max(4, h // 24), max(4, w // 24))).astype(np.float32)
    bg = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)

    # Subtle vertical lane streaks
    lane_profile = rng.normal(0.0, 5.0, size=(1, max(4, w // 8))).astype(np.float32)
    lane_streaks = cv2.resize(lane_profile, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = bg + lane_streaks

    # Medium-scale gel blotches + fine film grain
    med = rng.normal(0.0, 10.0, size=(max(4, h // 6), max(4, w // 6))).astype(np.float32)
    bg = bg + cv2.resize(med, (w, h), interpolation=cv2.INTER_CUBIC)

    # Add 2-3 protein band rows across 5-6 lanes
    n_lanes = int(rng.integers(5, 7))
    n_rows = int(rng.integers(2, 4))
    lane_xs = np.linspace(w * 0.12, w * 0.88, n_lanes)
    row_ys = np.linspace(h * 0.22, h * 0.78, n_rows)

    band_layer = np.zeros((h, w), dtype=np.float32)
    for ry in row_ys:
        for lx in lane_xs:
            cx = float(lx + rng.uniform(-6.0, 6.0))
            cy = float(ry + rng.uniform(-5.0, 5.0))
            rx = float(rng.uniform(16.0, 28.0))
            ry_rad = float(rng.uniform(5.0, 11.0))
            strength = float(rng.uniform(75.0, 165.0))
            angle = float(rng.uniform(-7.0, 7.0))

            blob = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(
                blob,
                (int(round(cx)), int(round(cy))),
                (int(round(rx)), int(round(ry_rad))),
                angle,
                0,
                360,
                strength,
                -1,
            )
            # Slight irregular sub-lobe for realistic gel smile/smear
            cv2.ellipse(
                blob,
                (int(round(cx + rng.uniform(-6, 6))), int(round(cy + rng.uniform(-2, 2)))),
                (int(round(rx * 0.7)), int(round(ry_rad * 0.75))),
                angle,
                0,
                360,
                strength * 0.45,
                -1,
            )
            band_layer += blob

    band_layer = cv2.GaussianBlur(band_layer, (0, 0), sigmaX=4.2, sigmaY=2.6)
    img = bg - band_layer

    # Add realistic non-specific faint speckles and CCD/film grain
    for _ in range(int(rng.integers(25, 55))):
        sx = int(rng.integers(4, w - 4))
        sy = int(rng.integers(4, h - 4))
        sr = int(rng.integers(1, 4))
        delta = float(rng.uniform(-45.0, -15.0))
        cv2.circle(img, (sx, sy), sr, float(img[sy, sx] + delta), -1)

    grain = rng.normal(0.0, 11.0, size=(h, w)).astype(np.float32)
    img = cv2.GaussianBlur(img, (3, 3), 0.6) + grain
    return np.clip(img, 0, 255).astype(np.uint8)


def make_microscopy(
    rng: np.random.Generator, h: int = 340, w: int = 420, *, mode: str = "ihc"
) -> np.ndarray:
    """Synthesize realistic IHC (brightfield) or fluorescence microscopy texture."""
    # Multi-scale tissue stroma / cytoplasmic background
    coarse = rng.normal(0.0, 22.0, size=(max(4, h // 16), max(4, w // 16))).astype(np.float32)
    mid = rng.normal(0.0, 16.0, size=(max(4, h // 6), max(4, w // 6))).astype(np.float32)
    base = (
        cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        + cv2.resize(mid, (w, h), interpolation=cv2.INTER_CUBIC)
    )

    if mode == "ihc":
        img = 188.0 + base
        # Cell nuclei (dark hematoxylin-stained ellipsoids) + DAB brown-stained clusters
        n_nuclei = int(rng.integers(90, 150))
        for _ in range(n_nuclei):
            cx = int(rng.integers(6, w - 6))
            cy = int(rng.integers(6, h - 6))
            ax = int(rng.integers(4, 11))
            ay = int(rng.integers(3, 9))
            ang = float(rng.uniform(0, 180))
            val = float(rng.uniform(35.0, 115.0))
            cv2.ellipse(img, (cx, cy), (ax, ay), ang, 0, 360, val, -1)
        # Fine chromatin speckles inside nuclei
        speckle = rng.normal(0.0, 14.0, size=(h, w)).astype(np.float32)
        img = cv2.GaussianBlur(img, (3, 3), 0.9) + speckle
    else:
        # Fluorescence (DAPI / GFP): dark background + bright glowing nuclei and puncta
        img = 32.0 + base * 0.45
        n_cells = int(rng.integers(75, 130))
        layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(n_cells):
            cx = int(rng.integers(8, w - 8))
            cy = int(rng.integers(8, h - 8))
            ax = int(rng.integers(5, 13))
            ay = int(rng.integers(4, 11))
            ang = float(rng.uniform(0, 180))
            val = float(rng.uniform(110.0, 230.0))
            cv2.ellipse(layer, (cx, cy), (ax, ay), ang, 0, 360, val, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=1.8, sigmaY=1.8)
        # Bright subcellular puncta
        for _ in range(int(rng.integers(80, 140))):
            px = int(rng.integers(4, w - 4))
            py = int(rng.integers(4, h - 4))
            cv2.circle(layer, (px, py), int(rng.integers(1, 3)), float(rng.uniform(160, 255)), -1)
        noise = rng.normal(0.0, 10.0, size=(h, w)).astype(np.float32)
        img = img + layer + noise

    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Negative control generators
# ---------------------------------------------------------------------------


def make_bar_chart(rng: np.random.Generator, h: int = 420, w: int = 520) -> np.ndarray:
    """Pure vector bar chart with axes, error bars, ticks, and labels."""
    im = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(im)
    # Axes
    draw.line([(70, 40), (70, 350), (480, 350)], fill=0, width=2)
    # Y-axis ticks and labels
    for idx, y in enumerate(range(70, 351, 56)):
        draw.line([(63, y), (70, y)], fill=0, width=2)
        draw.text((28, y - 6), f"{(5 - idx) * 20}", fill=0)

    heights = rng.integers(70, 240, size=5)
    err_bars = rng.integers(12, 32, size=5)
    shades = [70, 120, 165, 95, 145]
    for i, (bh, eb, shade) in enumerate(zip(heights, err_bars, shades)):
        x0 = 100 + i * 72
        x1 = x0 + 44
        top = 350 - int(bh)
        draw.rectangle([x0, top, x1, 349], fill=shade, outline=0, width=2)
        xm = (x0 + x1) // 2
        draw.line([(xm, top - int(eb)), (xm, top + int(eb))], fill=0, width=2)
        draw.line([(xm - 8, top - int(eb)), (xm + 8, top - int(eb))], fill=0, width=2)
        draw.line([(xm - 8, top + int(eb)), (xm + 8, top + int(eb))], fill=0, width=2)
        draw.text((x0 + 6, 360), f"Grp {i + 1}", fill=0)

    draw.text((195, 14), "Relative Expression (%)", fill=0)
    return np.asarray(im, dtype=np.uint8)


def make_kaplan_meier(rng: np.random.Generator, h: int = 420, w: int = 520) -> np.ndarray:
    """Pure vector Kaplan-Meier survival step curves with legend and censored ticks."""
    im = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 70, 45, 475, 345
    draw.line([(x0, y0), (x0, y1), (x1, y1)], fill=0, width=2)
    for idx, y in enumerate(range(y0, y1 + 1, 60)):
        draw.line([(x0 - 6, y), (x0, y)], fill=0, width=2)
        draw.text((24, y - 6), f"{1.0 - idx * 0.2:.1f}", fill=0)
    for idx, x in enumerate(range(x0, x1 + 1, 80)):
        draw.line([(x, y1), (x, y1 + 6)], fill=0, width=2)
        draw.text((x - 6, y1 + 12), f"{idx * 12}", fill=0)

    # Two distinct survival step curves
    for curve_idx, (color, drop_scale) in enumerate([(20, 0.08), (110, 0.16)]):
        surv = 1.0
        px = x0
        py = y0
        steps = np.sort(rng.integers(x0 + 15, x1 - 10, size=12))
        for sx in steps:
            sx = int(sx)
            draw.line([(px, py), (sx, py)], fill=color, width=2)
            # Censored tick
            draw.line([(sx, py - 4), (sx, py + 4)], fill=color, width=1)
            surv = max(0.05, surv - float(rng.uniform(0.02, drop_scale)))
            ny = int(y1 - surv * (y1 - y0))
            draw.line([(sx, py), (sx, ny)], fill=color, width=2)
            px, py = sx, ny
        draw.line([(px, py), (x1, py)], fill=color, width=2)

    # Legend box (identical template across curves)
    draw.rectangle([320, 62, 462, 126], fill=255, outline=0, width=1)
    draw.line([(332, 82), (368, 82)], fill=20, width=2)
    draw.text((376, 76), "High MYCN", fill=0)
    draw.line([(332, 106), (368, 106)], fill=110, width=2)
    draw.text((376, 100), "Low MYCN", fill=0)
    draw.text((195, 385), "Months", fill=0)
    draw.text((90, 315), "Log-rank p < 0.001", fill=0)
    return np.asarray(im, dtype=np.uint8)


def _draw_biorender_icon(draw: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
    """Draw a repeated BioRender-like schematic motif (cell, receptor, antibody, arrow)."""
    # Stylized cell membrane circle + nucleus
    draw.ellipse([ox + 10, oy + 15, ox + 90, oy + 95], fill=232, outline=40, width=2)
    draw.ellipse([ox + 32, oy + 38, ox + 68, oy + 74], fill=185, outline=40, width=2)
    # Receptor Y-shape on membrane
    draw.line([(ox + 90, oy + 55), (ox + 112, oy + 55)], fill=20, width=3)
    draw.line([(ox + 112, oy + 55), (ox + 125, oy + 42)], fill=20, width=3)
    draw.line([(ox + 112, oy + 55), (ox + 125, oy + 68)], fill=20, width=3)
    # Arrow to downstream pathway box
    draw.line([(ox + 135, oy + 55), (ox + 175, oy + 55)], fill=0, width=2)
    draw.polygon([(ox + 175, oy + 49), (ox + 186, oy + 55), (ox + 175, oy + 61)], fill=0)
    draw.rounded_rectangle([ox + 192, oy + 34, ox + 268, oy + 76], radius=8, fill=240, outline=20, width=2)
    draw.text((ox + 205, oy + 49), "PI3K/AKT", fill=0)


def make_composite_negative(rng: np.random.Generator) -> np.ndarray:
    """Multi-panel figure with IDENTICAL axes, scale bars, and BioRender icons,
    but DIFFERENT random biological blot and microscopy textures."""
    w, h = 680, 500
    im = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(im)

    # Identical panel labels and frames
    for label, x, y in [("A", 12, 10), ("B", 352, 10), ("C", 12, 260), ("D", 352, 260)]:
        draw.text((x, y), label, fill=0)

    # Panel A: Identical bar chart frame/axes/ticks, slightly different bar heights
    ax0, ay0, ax1, ay1 = 50, 35, 320, 225
    draw.line([(ax0, ay0), (ax0, ay1), (ax1, ay1)], fill=0, width=2)
    for y in range(ay0 + 20, ay1, 35):
        draw.line([(ax0 - 5, y), (ax0, y)], fill=0, width=2)
    for i in range(4):
        bh = int(rng.integers(40, 150))
        bx0 = ax0 + 25 + i * 58
        draw.rectangle([bx0, ay1 - bh, bx0 + 34, ay1 - 1], fill=130, outline=0, width=2)

    # Panel D: Identical BioRender-like schematic icon (repeated twice to also stress copy-move!)
    draw.rectangle([365, 275, 660, 485], outline=60, width=1)
    _draw_biorender_icon(draw, 375, 282)
    _draw_biorender_icon(draw, 375, 382)

    canvas = np.asarray(im, dtype=np.uint8).copy()

    # Panel B: Unique Western blot texture + identical border & scale bar
    blot = make_western_blot(rng, 200, 290)
    canvas[30:230, 370:660] = blot
    cv2.rectangle(canvas, (370, 30), (659, 229), 0, 2)
    # Identical scale bar overlay
    cv2.rectangle(canvas, (585, 208), (645, 218), 255, -1)
    cv2.rectangle(canvas, (585, 208), (645, 218), 0, 1)

    # Panel C: Unique IHC microscopy texture + identical border & scale bar
    ihc = make_microscopy(rng, 200, 290, mode="ihc")
    canvas[280:480, 35:325] = ihc
    cv2.rectangle(canvas, (35, 280), (324, 479), 0, 2)
    cv2.rectangle(canvas, (250, 458), (310, 468), 255, -1)
    cv2.rectangle(canvas, (250, 458), (310, 468), 0, 1)

    return canvas


# ---------------------------------------------------------------------------
# Transformation helpers
# ---------------------------------------------------------------------------


def rotate_crop(panel: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate panel by angle_deg and return a clean interior crop without black borders."""
    h, w = panel.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rot = cv2.warpAffine(panel, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    # Crop inner 78% to avoid border reflection artifacts
    my, mx = int(h * 0.11), int(w * 0.11)
    return np.ascontiguousarray(rot[my : h - my, mx : w - mx])


def jpeg_recompress(arr: np.ndarray, quality: int = 60) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)


def embed_panel(bg: np.ndarray, panel: np.ndarray, y0: int, x0: int) -> np.ndarray:
    out = bg.copy()
    ph, pw = panel.shape
    out[y0 : y0 + ph, x0 : x0 + pw] = panel
    return out


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def run_benchmark() -> int:
    t_start = time.monotonic()
    rng = np.random.default_rng(2026)

    # 1. Real positive control: replication/manifest.json
    rep_dir = Path("replication")
    rep_manifest = json.loads((rep_dir / "manifest.json").read_text())
    rep_records = []
    for entry in rep_manifest:
        p = (rep_dir / entry["file"]).resolve()
        rep_records.append(
            {
                "file": str(p),
                "paper": entry["paper"],
                "sha256": digest(p.read_bytes()),
            }
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        rep_rows = screen(
            rep_records,
            use_sift="indexed",
            cache_dir=tmp_dir / "rep_cache",
            copy_move=False,
        )
        rep_cross = [r for r in rep_rows if r["a"]["paper"] != r["b"]["paper"]]
        real_hit = len(rep_cross) >= 1

        # 2. Build synthetic corpus (positives + negatives)
        img_dir = tmp_dir / "synth"
        img_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict] = []

        def save_rec(name: str, arr: np.ndarray, *, fmt: str = "PNG", quality: int = 95) -> str:
            ext = "jpg" if fmt == "JPEG" else "png"
            path = img_dir / f"{name}.{ext}"
            if fmt == "JPEG":
                Image.fromarray(arr).save(path, format="JPEG", quality=quality)
            else:
                Image.fromarray(arr).save(path)
            records.append(
                {
                    "file": str(path.resolve()),
                    "paper": name,
                    "sha256": digest(path.read_bytes()),
                }
            )
            return name

        expected_by_transform: dict[str, list[tuple[str, str]]] = {
            "1. Exact sub-panel crop": [],
            "2. Horizontal mirror": [],
            "3. Contrast invert": [],
            "4. Mirror + invert": [],
            "5. Rotation (12 deg)": [],
            "6. Scale (0.82x) + B/C": [],
            "7. JPEG Q60 recompress": [],
            "8. Within-figure copy-move": [],
        }

        modalities = [
            ("blot", lambda r: make_western_blot(r, 340, 460)),
            ("ihc", lambda r: make_microscopy(r, 360, 440, mode="ihc")),
            ("fluor", lambda r: make_microscopy(r, 360, 440, mode="fluor")),
        ]

        for mod_name, gen_fn in modalities:
            src = gen_fn(rng)
            src_paper = save_rec(f"pos_{mod_name}_src", src)
            sh, sw = src.shape
            # Sub-panel of size ~210x240
            ph, pw = 210, 240
            panel = src[45 : 45 + ph, 75 : 75 + pw].copy()

            # 1. Exact sub-panel crop embedded in different background
            t1 = embed_panel(gen_fn(rng), panel, 80, 120)
            p1 = save_rec(f"pos_{mod_name}_crop", t1)
            expected_by_transform["1. Exact sub-panel crop"].append((src_paper, p1))

            # 2. Horizontal mirror
            t2 = embed_panel(gen_fn(rng), panel[:, ::-1], 70, 110)
            p2 = save_rec(f"pos_{mod_name}_mirror", t2)
            expected_by_transform["2. Horizontal mirror"].append((src_paper, p2))

            # 3. Contrast invert
            t3 = embed_panel(gen_fn(rng), 255 - panel, 65, 105)
            p3 = save_rec(f"pos_{mod_name}_invert", t3)
            expected_by_transform["3. Contrast invert"].append((src_paper, p3))

            # 4. Mirror + invert
            t4 = embed_panel(gen_fn(rng), 255 - panel[:, ::-1], 75, 95)
            p4 = save_rec(f"pos_{mod_name}_mirinv", t4)
            expected_by_transform["4. Mirror + invert"].append((src_paper, p4))

            # 5. Rotation (12 degrees)
            rot_p = rotate_crop(panel, 12.0)
            t5 = embed_panel(gen_fn(rng), rot_p, 85, 115)
            p5 = save_rec(f"pos_{mod_name}_rot12", t5)
            expected_by_transform["5. Rotation (12 deg)"].append((src_paper, p5))

            # 6. Scale (0.82x) + brightness/contrast shift
            sc_h, sc_w = int(round(ph * 0.82)), int(round(pw * 0.82))
            scaled = cv2.resize(panel, (sc_w, sc_h), interpolation=cv2.INTER_AREA).astype(np.float32)
            shifted = np.clip(scaled * 1.18 - 18.0, 0, 255).astype(np.uint8)
            t6 = embed_panel(gen_fn(rng), shifted, 90, 130)
            p6 = save_rec(f"pos_{mod_name}_scale_bc", t6)
            expected_by_transform["6. Scale (0.82x) + B/C"].append((src_paper, p6))

            # 7. JPEG quality-60 recompression
            t7 = embed_panel(gen_fn(rng), jpeg_recompress(panel, quality=60), 75, 115)
            p7 = save_rec(f"pos_{mod_name}_jpeg60", t7, fmt="JPEG", quality=60)
            expected_by_transform["7. JPEG Q60 recompress"].append((src_paper, p7))

            # 8. Within-figure copy-move
            cm = gen_fn(rng)
            if mod_name == "blot":
                # Shifted blot lane inside the same figure
                lane_patch = cm[45:265, 50:190].copy()
                cm[55:275, 250:390] = lane_patch
            else:
                # Mirrored microscopy region inside the same figure
                reg_patch = cm[30:190, 30:190].copy()
                cm[165:325, 230:390] = reg_patch[:, ::-1]
            p8 = save_rec(f"pos_{mod_name}_copymove", cm)
            expected_by_transform["8. Within-figure copy-move"].append((p8, p8))

        # Negative controls
        neg_bar = [save_rec(f"neg_bar_{i}", make_bar_chart(rng)) for i in range(3)]
        neg_km = [save_rec(f"neg_km_{i}", make_kaplan_meier(rng)) for i in range(3)]
        neg_comp = [save_rec(f"neg_comp_{i}", make_composite_negative(rng)) for i in range(4)]
        neg_all = set(neg_bar + neg_km + neg_comp)

        rows = screen(
            records,
            use_sift="indexed",
            cache_dir=tmp_dir / "synth_cache",
            copy_move=True,
        )

    elapsed = time.monotonic() - t_start

    # Collect detected unordered paper pairs
    found_pairs: set[tuple[str, str]] = set()
    for r in rows:
        pa, pb = r["a"]["paper"], r["b"]["paper"]
        found_pairs.add((pa, pb))
        found_pairs.add((pb, pa))

    # Count negative-control false positives (any candidate involving any neg_* image)
    neg_fp_rows = [
        r for r in rows if r["a"]["paper"] in neg_all or r["b"]["paper"] in neg_all
    ]
    neg_bar_fp = sum(
        1 for r in neg_fp_rows if r["a"]["paper"] in neg_bar or r["b"]["paper"] in neg_bar
    )
    neg_km_fp = sum(
        1 for r in neg_fp_rows if r["a"]["paper"] in neg_km or r["b"]["paper"] in neg_km
    )
    neg_comp_fp = sum(
        1 for r in neg_fp_rows if r["a"]["paper"] in neg_comp or r["b"]["paper"] in neg_comp
    )

    # Also check cross-modality / unintended positive-vs-positive false positives
    expected_set = set()
    for pairs in expected_by_transform.values():
        for a, b in pairs:
            expected_set.add((a, b))
            expected_set.add((b, a))
    # Note: two derived targets of the same source (e.g. crop vs mirror) legitimately share the same panel!
    # So only flag cross-modality pairs (e.g. blot vs ihc) as false positives.
    cross_mod_fp = []
    for r in rows:
        pa, pb = r["a"]["paper"], r["b"]["paper"]
        if pa.startswith("pos_") and pb.startswith("pos_"):
            if pa.split("_")[1] != pb.split("_")[1]:
                cross_mod_fp.append((pa, pb, r["method"], r.get("inliers")))

    # Print summary table
    print("=" * 72)
    print("ONCOLOGY FORENSICS BENCHMARK SUMMARY")
    print("=" * 72)
    print(f"{'Category / Transform':<38} {'Detected':>10} {'Total':>8} {'Recall':>10}")
    print("-" * 72)
    print(
        f"{'0. Real Positive (Lukiw 2018 vs 2019)':<38} {int(real_hit):>10} {1:>8} {100.0 * int(real_hit):>9.1f}%"
    )

    total_pos = 1
    total_hit = int(real_hit)
    for label, pairs in expected_by_transform.items():
        hits = sum(1 for a, b in pairs if (a, b) in found_pairs)
        tot = len(pairs)
        total_pos += tot
        total_hit += hits
        print(f"{label:<38} {hits:>10} {tot:>8} {100.0 * hits / tot:>9.1f}%")

    print("-" * 72)
    total_recall = 100.0 * total_hit / total_pos
    print(f"{'TOTAL POSITIVE RECALL':<38} {total_hit:>10} {total_pos:>8} {total_recall:>9.1f}%")
    print("=" * 72)
    print("NEGATIVE CONTROLS (Target: 0 false positives)")
    print("-" * 72)
    print(f"  Pure bar charts (3 figs):                 {neg_bar_fp} FP")
    print(f"  Kaplan-Meier step curves (3 figs):        {neg_km_fp} FP")
    print(f"  Composite w/ shared axes/icons (4 figs):  {neg_comp_fp} FP")
    print(f"  Cross-modality positive FP:               {len(cross_mod_fp)} FP")
    print(f"  TOTAL NEGATIVE-CONTROL FALSE POSITIVES:   {len(neg_fp_rows)} FP")
    print("=" * 72)
    print(f"Total wall-clock runtime: {elapsed:.2f}s")

    if neg_fp_rows:
        print("\nNegative-control FP details:")
        for r in neg_fp_rows:
            print(
                f"  - {r['a']['paper']} <-> {r['b']['paper']} | {r['method']} | "
                f"variant={r.get('variant')} inliers={r.get('inliers')} "
                f"box_a={r['box_a']} box_b={r['box_b']}"
            )
    if cross_mod_fp:
        print("\nCross-modality FP details:", cross_mod_fp)

    ok = total_recall >= 95.0 and len(neg_fp_rows) == 0 and len(cross_mod_fp) == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run_benchmark())
