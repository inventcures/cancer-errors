"""Comprehensive unit tests for the upgraded image forensics engine (geometry.py + audit.py)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from audit import digest, screen
from geometry import (
    FeatureCache,
    build_content_mask,
    compare,
    compare_cached,
    detect_copy_move,
    extract_features,
    is_photo_like,
    photo_score,
    shortlist_faiss,
)


def _make_texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Create a realistic multi-scale biological-like grayscale texture (smooth + fine grain)."""
    coarse = rng.integers(30, 225, size=(max(4, h // 8), max(4, w // 8)), dtype=np.uint8)
    smooth = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fine = rng.normal(0, 18.0, size=(h, w)).astype(np.float32)
    return np.clip(smooth + fine, 0, 255).astype(np.uint8)


def _make_bar_chart(h: int = 400, w: int = 500) -> np.ndarray:
    """Create a synthetic pure vector bar chart on a white background."""
    img = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(img)
    # Axes
    draw.line([(60, 40), (60, 340), (460, 340)], fill=0, width=2)
    # Solid bars
    bars = [(100, 140, 160), (190, 230, 210), (280, 320, 120), (370, 410, 260)]
    for x0, x1, top in bars:
        draw.rectangle([x0, top, x1, 339], fill=120, outline=0, width=2)
    # Tick marks
    for y in range(60, 341, 40):
        draw.line([(54, y), (60, y)], fill=0, width=2)
    return np.asarray(img, dtype=np.uint8)


class PhotoFilterTests(unittest.TestCase):
    def test_rejects_pure_bar_chart(self):
        chart = _make_bar_chart()
        ok, metrics = is_photo_like(chart)
        self.assertFalse(ok, f"Bar chart should be rejected, got {metrics}")
        self.assertIn("reason", metrics)
        self.assertNotEqual(metrics["reason"], "ok")

    def test_accepts_random_noise_and_bio_texture(self):
        rng = np.random.default_rng(42)
        noise = rng.integers(0, 256, size=(160, 160), dtype=np.uint8)
        ok_noise, m_noise = is_photo_like(noise)
        self.assertTrue(ok_noise, f"Random noise must pass photo filter: {m_noise}")

        bio = _make_texture(rng, 256, 256)
        ok_bio, m_bio = is_photo_like(bio)
        self.assertTrue(ok_bio, f"Bio texture must pass photo filter: {m_bio}")
        self.assertGreater(photo_score(bio)["score"], 0.4)

    def test_accepts_composite_figure_with_chart_and_blot(self):
        rng = np.random.default_rng(7)
        canvas = _make_bar_chart(400, 600).copy()
        # Place a 160x160 biological texture panel in the top-right corner (~10% of area).
        canvas[20:180, 420:580] = _make_texture(rng, 160, 160)
        ok, metrics = is_photo_like(canvas)
        self.assertTrue(ok, f"Composite figure with blot panel must pass: {metrics}")


class ContentMaskTests(unittest.TestCase):
    def test_suppresses_axes_and_isolated_text_preserves_texture(self):
        rng = np.random.default_rng(11)
        canvas = np.full((300, 400), 255, dtype=np.uint8)
        # Long horizontal and vertical axis lines
        cv2.line(canvas, (30, 260), (370, 260), 0, 2)
        cv2.line(canvas, (30, 30), (30, 260), 0, 2)
        # Isolated small dark glyphs on uniform white background
        for x in (60, 100, 140):
            cv2.putText(canvas, "A", (x, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
        # Textured biological region
        canvas[50:220, 120:340] = _make_texture(rng, 170, 220)

        mask = build_content_mask(canvas)
        self.assertEqual(mask.shape, canvas.shape)
        self.assertEqual(mask.dtype, np.uint8)
        # Axis line pixels should be suppressed (0)
        self.assertEqual(mask[260, 200], 0)
        self.assertEqual(mask[150, 30], 0)
        # Textured biological region should be overwhelmingly preserved (>90%)
        tex_keep = (mask[60:210, 130:330] > 0).mean()
        self.assertGreater(tex_keep, 0.90)

    def test_fallback_when_mask_drops_too_much(self):
        # An image consisting almost entirely of thin grid lines should trigger graceful fallback.
        grid = np.full((200, 200), 255, dtype=np.uint8)
        for p in range(10, 195, 10):
            cv2.line(grid, (0, p), (199, p), 0, 1)
            cv2.line(grid, (p, 0), (p, 199), 0, 1)
        mask = build_content_mask(grid)
        # Fallback returns all-255 rather than dropping >85% of non-uniform pixels.
        self.assertTrue((mask == 255).all())


class FeatureCacheAndShortlistTests(unittest.TestCase):
    def test_cache_scaling_and_disk_reuse(self):
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Create a large image (> max_dim) to verify coordinate rescaling.
            large = _make_texture(rng, 1800, 2000)
            p = d / "large.png"
            Image.fromarray(large).save(p)

            feat = extract_features(p, max_dim=1000, use_mask=False, photo_filter=True)
            self.assertTrue(feat["has_features"])
            self.assertEqual(feat["width"], 2000)
            self.assertEqual(feat["height"], 1800)
            self.assertAlmostEqual(feat["scale_x"], 2.0, places=2)
            pts, desc = feat["variants"]["identity"]
            self.assertGreater(len(pts), 50)
            # Keypoints must span original image coordinate range (> 1000px).
            self.assertGreater(pts[:, 0].max(), 1200.0)
            # RootSIFT descriptors must be L2-normalized and non-negative.
            norms = np.linalg.norm(desc, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-4)
            self.assertGreaterEqual(float(desc.min()), 0.0)

            rec = [{"file": str(p), "sha256": digest(p.read_bytes()), "paper": "P1"}]
            fc = FeatureCache(cache_dir=d / "cache", max_dim=1000, workers=1)
            _, s1 = fc.get_many(rec, photo_filter=True)
            self.assertEqual(s1["extracted"], 1)
            self.assertEqual(s1["cache_hits"], 0)
            _, s2 = fc.get_many(rec, photo_filter=True)
            self.assertEqual(s2["extracted"], 0)
            self.assertEqual(s2["cache_hits"], 1)

    def test_faiss_4variant_shortlist_finds_mirror_invert(self):
        rng = np.random.default_rng(23)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            panel = _make_texture(rng, 160, 160)
            img_a = _make_texture(rng, 360, 360)
            img_a[40:200, 40:200] = panel

            img_b = _make_texture(rng, 360, 360)
            # Mirror + invert the duplicated panel in img_b
            img_b[140:300, 150:310] = 255 - panel[:, ::-1]

            img_c = _make_texture(rng, 360, 360)

            recs = []
            for idx, arr in enumerate((img_a, img_b, img_c)):
                p = d / f"{idx}.png"
                Image.fromarray(arr).save(p)
                recs.append({"file": str(p), "sha256": digest(p.read_bytes()), "paper": str(idx)})

            fc = FeatureCache(cache_dir=d / "cache", workers=1)
            feats, _ = fc.get_many(recs, photo_filter=True)
            pairs, _df = shortlist_faiss(recs, feats)
            self.assertIn((0, 1), pairs)
            self.assertNotIn((0, 2), pairs)


class MultiRegionAndCopyMoveTests(unittest.TestCase):
    def test_multi_region_ransac_peeling(self):
        rng = np.random.default_rng(31)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            panel1 = _make_texture(rng, 140, 140)
            panel2 = _make_texture(rng, 140, 140)

            img_a = _make_texture(rng, 400, 400)
            img_a[20:160, 20:160] = panel1
            img_a[220:360, 220:360] = panel2

            # Put panel1 at a different translation AND panel2 mirrored in img_b.
            img_b = _make_texture(rng, 400, 400)
            img_b[220:360, 30:170] = panel1
            img_b[30:170, 230:370] = panel2[:, ::-1]

            pa, pb = d / "a.png", d / "b.png"
            Image.fromarray(img_a).save(pa)
            Image.fromarray(img_b).save(pb)

            fa = extract_features(pa, use_mask=False, photo_filter=False)
            fb = extract_features(pb, use_mask=False, photo_filter=False)
            regions = compare_cached(fa, fb, max_regions=3)
            self.assertGreaterEqual(len(regions), 2, f"Expected >=2 independent regions, got {len(regions)}")
            variants_found = {r["variant"] for r in regions}
            self.assertTrue({"identity", "mirror"} <= variants_found)

            # Backward-compatible compare() still returns a single dict.
            single = compare(pa, Image.open(pb).convert("L"), {})
            self.assertIsNotNone(single)
            self.assertEqual(single["method"], "RootSIFT")

    def test_within_figure_copy_move_identity_and_mirror(self):
        rng = np.random.default_rng(37)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Clean image -> no copy-move
            clean = _make_texture(rng, 360, 360)
            p_clean = d / "clean.png"
            Image.fromarray(clean).save(p_clean)
            f_clean = extract_features(p_clean, use_mask=False, photo_filter=False)
            self.assertEqual(detect_copy_move(f_clean), [])

            # Identity copy-move
            cm_id = _make_texture(rng, 380, 380)
            patch = _make_texture(rng, 120, 120)
            cm_id[30:150, 30:150] = patch
            cm_id[210:330, 210:330] = patch
            p_id = d / "cm_id.png"
            Image.fromarray(cm_id).save(p_id)
            f_id = extract_features(p_id, use_mask=False, photo_filter=False)
            hits_id = detect_copy_move(f_id)
            self.assertGreaterEqual(len(hits_id), 1)
            self.assertEqual(hits_id[0]["method"], "RootSIFT-copymove")
            self.assertEqual(hits_id[0]["variant"], "identity")
            self.assertGreaterEqual(hits_id[0]["inliers"], 12)

            # Mirror copy-move
            cm_mir = _make_texture(rng, 380, 380)
            cm_mir[30:150, 30:150] = patch
            cm_mir[210:330, 210:330] = patch[:, ::-1]
            p_mir = d / "cm_mir.png"
            Image.fromarray(cm_mir).save(p_mir)
            f_mir = extract_features(p_mir, use_mask=False, photo_filter=False)
            hits_mir = detect_copy_move(f_mir)
            self.assertGreaterEqual(len(hits_mir), 1)
            self.assertEqual(hits_mir[0]["method"], "RootSIFT-copymove")
            self.assertEqual(hits_mir[0]["variant"], "mirror")


class AuditCLIIntegrationTests(unittest.TestCase):
    def test_cli_flags_and_copymove_report_rendering(self):
        rng = np.random.default_rng(53)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cm = _make_texture(rng, 360, 360)
            patch = _make_texture(rng, 120, 120)
            cm[25:145, 25:145] = patch
            cm[200:320, 200:320] = patch
            Image.fromarray(cm).save(d / "cm.png")

            chart = _make_bar_chart()
            Image.fromarray(chart).save(d / "chart.png")

            manifest = d / "manifest.json"
            manifest.write_text(
                json.dumps(
                    [
                        {"file": "cm.png", "paper": "P_CM"},
                        {"file": "chart.png", "paper": "P_CHART"},
                    ]
                )
            )
            cache_dir = d / "custom_cache"
            out1 = d / "out1"
            subprocess.run(
                [
                    sys.executable,
                    "audit.py",
                    str(manifest),
                    str(out1),
                    "--indexed",
                    "--cache-dir",
                    str(cache_dir),
                    "--workers",
                    "1",
                ],
                check=True,
            )
            rows = json.loads((out1 / "matches.json").read_text())
            cm_rows = [r for r in rows if r["method"] == "RootSIFT-copymove"]
            self.assertEqual(len(cm_rows), 1)
            self.assertEqual(cm_rows[0]["a"]["paper"], "P_CM")
            self.assertEqual(cm_rows[0]["b"]["paper"], "P_CM")
            self.assertIn("Registered affine blend", (out1 / "index.html").read_text())
            self.assertTrue(any(cache_dir.glob("*.npz")))

            # Verify --no-copy-move disables copy-move detection.
            out2 = d / "out2"
            subprocess.run(
                [
                    sys.executable,
                    "audit.py",
                    str(manifest),
                    str(out2),
                    "--indexed",
                    "--cache-dir",
                    str(cache_dir),
                    "--no-copy-move",
                    "--no-photo-filter",
                    "--workers",
                    "1",
                ],
                check=True,
            )
            rows2 = json.loads((out2 / "matches.json").read_text())
            self.assertEqual([r for r in rows2 if r["method"] == "RootSIFT-copymove"], [])


if __name__ == "__main__":
    unittest.main()
