"""CPU RootSIFT forensics: photo filter, content masking, disk cache, FAISS shortlist, multi-region RANSAC, and copy-move detection."""

from __future__ import annotations

import concurrent.futures
import functools
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import faiss
import numpy as np
from PIL import Image, ImageOps

CACHE_VERSION = 1
VARIANTS = ("identity", "mirror", "invert", "mirror-invert")


def _to_gray_array(im) -> np.ndarray:
    """Convert a PIL Image or numpy array to a 2D uint8 grayscale array."""
    if isinstance(im, np.ndarray):
        arr = im
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return np.ascontiguousarray(arr, dtype=np.uint8)
    return np.ascontiguousarray(np.asarray(im.convert("L")), dtype=np.uint8)


def _shannon_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / total
    return float(-(p * np.log2(p)).sum())


def photo_score(im_gray) -> dict:
    """Compute texture/gradient/histogram diagnostics to distinguish biological raster images from charts/tables/schematics."""
    arr = _to_gray_array(im_gray)
    h, w = arr.shape
    if min(h, w) < 32:
        return {
            "is_photo": False,
            "score": 0.0,
            "reason": "too-small",
            "entropy": 0.0,
            "grad_entropy": 0.0,
            "flat_ratio": 1.0,
            "continuous_grad_ratio": 0.0,
            "top3_bin_ratio": 1.0,
            "photo_tile_ratio": 0.0,
            "photo_tile_count": 0,
            "total_tiles": 0,
        }

    # Stride-subsample large images without interpolation so flat chart regions stay flat.
    if max(h, w) > 800:
        step = max(1, max(h, w) // 640)
        sample = arr[::step, ::step]
    else:
        sample = arr

    sh, sw = sample.shape
    s16 = sample.astype(np.int16)
    dx = np.abs(np.diff(s16, axis=1))[:-1, :]
    dy = np.abs(np.diff(s16, axis=0))[:, :-1]
    grad = dx + dy

    flat_ratio = float((grad <= 2).mean())
    continuous_grad_ratio = float(((grad >= 2) & (grad <= 40)).mean())

    h64, _ = np.histogram(sample, bins=64, range=(0, 256))
    entropy = _shannon_entropy(h64)

    h32, _ = np.histogram(sample, bins=32, range=(0, 256))
    top3_bin_ratio = float(np.sort(h32)[-3:].sum() / max(1, sample.size))

    g_hist, _ = np.histogram(np.clip(grad, 0, 127), bins=32, range=(0, 128))
    grad_entropy = _shannon_entropy(g_hist)

    # Local tile analysis so composite figures (e.g. bar charts + one Western blot/microscopy panel) pass.
    tile_size = min(64, sh, sw)
    photo_tile_count = 0
    total_tiles = 0
    gh, gw = grad.shape
    for y in range(0, gh - tile_size + 1, tile_size):
        for x in range(0, gw - tile_size + 1, tile_size):
            total_tiles += 1
            t_pix = sample[y : y + tile_size, x : x + tile_size]
            t_grad = grad[y : y + tile_size, x : x + tile_size]
            t_flat = float((t_grad <= 2).mean())
            if t_flat >= 0.78:
                continue
            t_cont = float(((t_grad >= 2) & (t_grad <= 40)).mean())
            t_h32, _ = np.histogram(t_pix, bins=32, range=(0, 256))
            t_top3 = float(np.sort(t_h32)[-3:].sum() / t_pix.size)
            if t_top3 >= 0.88:
                continue
            t_h64, _ = np.histogram(t_pix, bins=64, range=(0, 256))
            t_ent = _shannon_entropy(t_h64)
            if t_ent >= 2.3 and (t_cont >= 0.08 or t_ent >= 4.2):
                photo_tile_count += 1

    photo_tile_ratio = photo_tile_count / max(1, total_tiles)

    global_pass = (
        flat_ratio < 0.82
        and top3_bin_ratio < 0.85
        and entropy >= 2.4
        and (continuous_grad_ratio >= 0.08 or entropy >= 4.5)
    )
    tile_pass = (
        (photo_tile_count >= 2 and photo_tile_ratio >= 0.04)
        or (total_tiles <= 4 and photo_tile_count >= 1)
    )
    is_photo = bool(global_pass or tile_pass)

    if is_photo:
        reason = "ok"
    elif flat_ratio >= 0.82 or top3_bin_ratio >= 0.85:
        reason = "flat-vector-chart"
    elif entropy < 2.4:
        reason = "low-entropy"
    else:
        reason = "few-continuous-tones"

    score = float(
        np.clip(
            0.30 * (1.0 - flat_ratio)
            + 0.25 * min(1.0, entropy / 5.5)
            + 0.25 * min(1.0, continuous_grad_ratio * 4.0)
            + 0.20 * min(1.0, photo_tile_ratio * 3.0),
            0.0,
            1.0,
        )
    )
    return {
        "is_photo": is_photo,
        "score": round(score, 4),
        "reason": reason,
        "entropy": round(entropy, 4),
        "grad_entropy": round(grad_entropy, 4),
        "flat_ratio": round(flat_ratio, 4),
        "continuous_grad_ratio": round(continuous_grad_ratio, 4),
        "top3_bin_ratio": round(top3_bin_ratio, 4),
        "photo_tile_ratio": round(photo_tile_ratio, 4),
        "photo_tile_count": photo_tile_count,
        "total_tiles": total_tiles,
    }


def is_photo_like(im_gray) -> tuple[bool, dict]:
    """Return (is_photo, diagnostics_dict) for a grayscale image."""
    metrics = photo_score(im_gray)
    return metrics["is_photo"], metrics


def build_content_mask(im_gray) -> np.ndarray:
    """Build a uint8 mask (255=keep, 0=suppress) removing chart axes, frames, and isolated text/ticks on uniform backgrounds."""
    arr = _to_gray_array(im_gray)
    h, w = arr.shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    if min(h, w) < 64:
        return mask

    # 1. Suppress long straight horizontal/vertical high-contrast lines (axes, borders, table rules).
    gx = cv2.Sobel(arr, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(arr, cv2.CV_16S, 0, 1, ksize=3)
    abs_gx = np.abs(gx)
    abs_gy = np.abs(gy)

    h_edge = ((abs_gy > 40) & (abs_gx < 20)).astype(np.uint8) * 255
    v_edge = ((abs_gx > 40) & (abs_gy < 20)).astype(np.uint8) * 255

    lh = min(120, max(30, int(w * 0.12)))
    lv = min(120, max(30, int(h * 0.12)))
    h_lines = cv2.morphologyEx(h_edge, cv2.MORPH_OPEN, np.ones((1, lh), np.uint8))
    v_lines = cv2.morphologyEx(v_edge, cv2.MORPH_OPEN, np.ones((lv, 1), np.uint8))
    lines = cv2.bitwise_or(h_lines, v_lines)
    if lines.any():
        lines = cv2.dilate(lines, np.ones((5, 5), np.uint8))
        mask[lines > 0] = 0

    # 2. Suppress isolated small high-contrast components (text labels, numbers, ticks) on locally uniform backgrounds.
    kernel9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(arr, cv2.MORPH_BLACKHAT, kernel9)
    tophat = cv2.morphologyEx(arr, cv2.MORPH_TOPHAT, kernel9)
    text_mask = np.zeros((h, w), dtype=np.uint8)

    for stroke_map in (blackhat, tophat):
        binary = (stroke_map > 50).astype(np.uint8)
        if not binary.any():
            continue
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            continue
        ws = stats[1:, cv2.CC_STAT_WIDTH]
        hs = stats[1:, cv2.CC_STAT_HEIGHT]
        areas = stats[1:, cv2.CC_STAT_AREA]
        cand_ids = np.where(
            (ws >= 2) & (ws <= 40) & (hs >= 4) & (hs <= 40) & (areas >= 4) & (areas <= 450)
        )[0] + 1
        # Cap per-map check to keep dense text figures fast.
        if len(cand_ids) > 1500:
            cand_ids = cand_ids[:1500]
        for cid in cand_ids:
            x = int(stats[cid, cv2.CC_STAT_LEFT])
            y = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            x0, y0 = max(0, x - 3), max(0, y - 3)
            x1, y1 = min(w, x + bw + 3), min(h, y + bh + 3)
            patch_arr = arr[y0:y1, x0:x1]
            patch_bin = binary[y0:y1, x0:x1]
            bg_pixels = patch_arr[patch_bin == 0]
            if bg_pixels.size < 8:
                continue
            bg_std = float(bg_pixels.std())
            if bg_std < 12.0:
                bg_mean = float(bg_pixels.mean())
                if bg_std < 8.0 or bg_mean > 220.0 or bg_mean < 35.0:
                    text_mask[y : y + bh, x : x + bw][labels[y : y + bh, x : x + bw] == cid] = 255

    if text_mask.any():
        text_mask = cv2.dilate(text_mask, np.ones((3, 3), np.uint8))
        mask[text_mask > 0] = 0

    # 3. Graceful fallback: never drop >85% of non-uniform pixels.
    non_uniform = (abs_gx + abs_gy) > 16
    non_uniform_count = int(non_uniform.sum())
    if non_uniform_count > 0:
        kept = int((non_uniform & (mask > 0)).sum())
        if kept / non_uniform_count < 0.15:
            return np.full((h, w), 255, dtype=np.uint8)

    return mask


def _rootsift_from_array(
    arr: np.ndarray,
    mask: np.ndarray | None,
    nfeatures: int,
    scale_x: float,
    scale_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    kps, desc = cv2.SIFT_create(nfeatures=nfeatures).detectAndCompute(arr, mask)
    if desc is None or len(kps) < 10:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 128), dtype=np.float32)

    order = np.argsort([-kp.response for kp in kps])
    pts = np.array([kps[idx].pt for idx in order], dtype=np.float32)
    pts[:, 0] *= scale_x
    pts[:, 1] *= scale_y

    d = desc[order].astype(np.float32)
    d /= d.sum(axis=1, keepdims=True) + 1e-9
    np.sqrt(d, out=d)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return pts, d


def features(im, *, use_mask: bool = False, nfeatures: int = 2500):
    """Extract RootSIFT (pts, descriptors) from a single grayscale image (backward compatible)."""
    arr = _to_gray_array(im)
    mask = build_content_mask(arr) if use_mask else None
    pts, desc = _rootsift_from_array(arr, mask, nfeatures, 1.0, 1.0)
    if len(pts) < 10:
        return None
    return pts, desc


def extract_features(
    path: str | Path,
    *,
    max_dim: int = 1200,
    nfeatures: int = 2000,
    use_mask: bool = True,
    photo_filter: bool = True,
) -> dict:
    """Extract 4-variant L2-normalized RootSIFT features and photo diagnostics for an image."""
    with Image.open(path) as src:
        gray = src.convert("L")
        orig_w, orig_h = gray.size
        arr_orig = np.ascontiguousarray(np.asarray(gray), dtype=np.uint8)

    photo_ok, metrics = is_photo_like(arr_orig)
    empty_variants = {
        name: (np.empty((0, 2), dtype=np.float32), np.empty((0, 128), dtype=np.float32))
        for name in VARIANTS
    }
    if photo_filter and not photo_ok:
        return {
            "path": str(path),
            "width": orig_w,
            "height": orig_h,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "is_photo": False,
            "has_features": False,
            "photo_metrics": metrics,
            "variants": empty_variants,
        }

    if max(orig_w, orig_h) > max_dim:
        scale = max_dim / max(orig_w, orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        arr = cv2.resize(arr_orig, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        arr = arr_orig

    scaled_h, scaled_w = arr.shape
    scale_x = orig_w / scaled_w
    scale_y = orig_h / scaled_h

    mask_id = build_content_mask(arr) if use_mask else None
    mask_mir = np.ascontiguousarray(mask_id[:, ::-1]) if mask_id is not None else None

    arr_mir = np.ascontiguousarray(arr[:, ::-1])
    arr_inv = np.ascontiguousarray(255 - arr)
    arr_mir_inv = np.ascontiguousarray(255 - arr_mir)

    var_data = {
        "identity": _rootsift_from_array(arr, mask_id, nfeatures, scale_x, scale_y),
        "mirror": _rootsift_from_array(arr_mir, mask_mir, nfeatures, scale_x, scale_y),
        "invert": _rootsift_from_array(arr_inv, mask_id, nfeatures, scale_x, scale_y),
        "mirror-invert": _rootsift_from_array(arr_mir_inv, mask_mir, nfeatures, scale_x, scale_y),
    }
    return {
        "path": str(path),
        "width": orig_w,
        "height": orig_h,
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
        "is_photo": photo_ok,
        "has_features": True,
        "photo_metrics": metrics,
        "variants": var_data,
    }


def _extract_worker(task: tuple) -> tuple[int, str, dict | None]:
    """Top-level worker for ProcessPoolExecutor (sets cv2.setNumThreads(1) to avoid oversubscription)."""
    idx, path, sha256, cache_file, max_dim, nfeatures, use_mask, photo_filter = task
    cv2.setNumThreads(1)
    feat = extract_features(
        path,
        max_dim=max_dim,
        nfeatures=nfeatures,
        use_mask=use_mask,
        photo_filter=photo_filter,
    )
    if cache_file is not None:
        _save_npz(Path(cache_file), feat)
        return idx, sha256, None
    return idx, sha256, feat


def _save_npz(cache_file: Path, feat: dict) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": np.int32(CACHE_VERSION),
        "width": np.int32(feat["width"]),
        "height": np.int32(feat["height"]),
        "scale_x": np.float32(feat["scale_x"]),
        "scale_y": np.float32(feat["scale_y"]),
        "is_photo": np.bool_(feat["is_photo"]),
        "has_features": np.bool_(feat["has_features"]),
        "photo_score": np.float32(feat["photo_metrics"].get("score", 0.0)),
        "photo_reason": np.array(feat["photo_metrics"].get("reason", "ok")),
    }
    for name in VARIANTS:
        pts, desc = feat["variants"][name]
        payload[f"pts_{name}"] = pts.astype(np.float32)
        payload[f"desc_{name}"] = desc.astype(np.float32)

    fd, tmp_name = tempfile.mkstemp(dir=cache_file.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez(tmp_name, **payload)
        os.replace(tmp_name, cache_file)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _load_npz(cache_file: Path) -> dict | None:
    if not cache_file.exists():
        return None
    try:
        with np.load(cache_file, allow_pickle=False) as data:
            if int(data["version"]) != CACHE_VERSION:
                return None
            var_data = {}
            for name in VARIANTS:
                var_data[name] = (
                    np.ascontiguousarray(data[f"pts_{name}"], dtype=np.float32),
                    np.ascontiguousarray(data[f"desc_{name}"], dtype=np.float32),
                )
            is_photo = bool(data["is_photo"])
            return {
                "width": int(data["width"]),
                "height": int(data["height"]),
                "scale_x": float(data["scale_x"]),
                "scale_y": float(data["scale_y"]),
                "is_photo": is_photo,
                "has_features": bool(data["has_features"]),
                "photo_metrics": {
                    "is_photo": is_photo,
                    "score": float(data["photo_score"]),
                    "reason": str(data["photo_reason"].item()),
                },
                "variants": var_data,
            }
    except Exception:
        return None


class FeatureCache:
    """Disk-backed cache of 4-variant RootSIFT features keyed by (sha256, CACHE_VERSION)."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        max_dim: int = 1200,
        nfeatures: int = 2000,
        use_mask: bool = True,
        workers: int | None = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(".feature_cache")
        self.max_dim = max_dim
        self.nfeatures = nfeatures
        self.use_mask = use_mask
        self.workers = workers if workers is not None else max(1, os.cpu_count() or 1)

    def cache_path(self, sha256: str) -> Path:
        return self.cache_dir / f"{sha256}_v{CACHE_VERSION}.npz"

    def load(self, sha256: str) -> dict | None:
        return _load_npz(self.cache_path(sha256))

    def save(self, sha256: str, feat: dict) -> None:
        _save_npz(self.cache_path(sha256), feat)

    def get_many(
        self,
        records: list[dict],
        *,
        photo_filter: bool = True,
    ) -> tuple[list[dict], dict]:
        """Load or extract features for all records in parallel."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        results: list[dict | None] = [None] * len(records)
        pending: list[tuple] = []
        hits = 0

        if len(records) >= 16 and self.workers > 1:
            load_workers = min(32, max(8, self.workers * 2))
            with concurrent.futures.ThreadPoolExecutor(max_workers=load_workers) as pool:
                loaded = list(pool.map(lambda rec: self.load(rec["sha256"]), records))
        else:
            loaded = [self.load(rec["sha256"]) for rec in records]

        for idx, (rec, cached) in enumerate(zip(records, loaded)):
            sha = rec["sha256"]
            if cached is not None and (cached["has_features"] or (photo_filter and not cached["is_photo"])):
                results[idx] = cached
                hits += 1
            else:
                pending.append(
                    (
                        idx,
                        rec["file"],
                        sha,
                        str(self.cache_path(sha)),
                        self.max_dim,
                        self.nfeatures,
                        self.use_mask,
                        photo_filter,
                    )
                )

        if pending:
            use_pool = len(pending) >= 4 and self.workers > 1
            if use_pool:
                pool_workers = min(self.workers, len(pending))
                with concurrent.futures.ProcessPoolExecutor(max_workers=pool_workers) as pool:
                    for idx, sha, feat in pool.map(_extract_worker, pending):
                        results[idx] = feat if feat is not None else self.load(sha)
            else:
                for task in pending:
                    idx, sha, feat = _extract_worker(task)
                    results[idx] = feat if feat is not None else self.load(sha)

        feats = []
        for rec, f in zip(records, results):
            if f is not None:
                f.setdefault("path", rec["file"])
                feats.append(f)
        skipped = sum(1 for f in feats if photo_filter and not f["is_photo"])
        stats = {
            "total": len(records),
            "cache_hits": hits,
            "extracted": len(pending),
            "photo_passed": len(records) - skipped,
            "photo_skipped": skipped,
        }
        return feats, stats


def bounds(points) -> list[int]:
    x, y, w, h = cv2.boundingRect(np.asarray(points, dtype=np.float32))
    return [int(x), int(y), int(x + w), int(y + h)]


def _box_iou(b1: list[int], b2: list[int]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(a1 + a2 - inter)


def _valid_affine(matrix: np.ndarray | None) -> bool:
    if matrix is None or matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
        return False
    linear = matrix[:, :2]
    det = abs(float(np.linalg.det(linear)))
    if not (0.2 <= det <= 5.0):
        return False
    sv = np.linalg.svd(linear, compute_uv=False)
    if sv[1] < 1e-6 or (sv[0] / sv[1]) > 2.5:
        return False
    return True


def _ratio_match(
    desc_b: np.ndarray,
    desc_a: np.ndarray,
    *,
    ratio: float = 0.72,
    valid_a_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized L2 Lowe ratio test on L2-normalized descriptors. Returns (idx_b, idx_a)."""
    if len(desc_b) < 2 or len(desc_a) < 2:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    sim = desc_b @ desc_a.T
    if valid_a_mask is not None:
        sim[:, ~valid_a_mask] = -1.0
    # Top-2 indices along axis 1.
    top2 = np.argpartition(sim, -2, axis=1)[:, -2:]
    rows = np.arange(len(desc_b))
    s0 = sim[rows, top2[:, 0]]
    s1 = sim[rows, top2[:, 1]]
    swap = s1 > s0
    best_idx = np.where(swap, top2[:, 1], top2[:, 0])
    best_sim = np.where(swap, s1, s0)
    second_sim = np.where(swap, s0, s1)

    d1_sq = np.maximum(0.0, 2.0 - 2.0 * best_sim)
    d2_sq = np.maximum(0.0, 2.0 - 2.0 * second_sim)
    keep = (best_sim > 0.5) & (d1_sq < (ratio * ratio) * d2_sq)
    return rows[keep].astype(np.int32), best_idx[keep].astype(np.int32)


def _peel_ransac(
    pts_a_all: np.ndarray,
    pts_b_all: np.ndarray,
    *,
    variant: str,
    width_b: int,
    method: str,
    min_inliers: int = 12,
    max_regions: int = 3,
    reproj_thresh: float = 3.0,
    max_self_iou: float | None = None,
    symmetric_dedup: bool = False,
    existing_boxes: list[tuple[list[int], list[int]]] | None = None,
) -> list[dict]:
    """Iterative multi-region affine RANSAC with inlier peeling."""
    total_good = len(pts_a_all)
    if total_good < min_inliers:
        return []

    remaining = np.ones(total_good, dtype=bool)
    found: list[dict] = []
    seen_boxes = list(existing_boxes) if existing_boxes else []

    for _ in range(max_regions):
        rem_idx = np.flatnonzero(remaining)
        if len(rem_idx) < min_inliers:
            break
        a_rem = pts_a_all[rem_idx]
        b_rem = pts_b_all[rem_idx]
        matrix, mask = cv2.estimateAffine2D(
            b_rem, a_rem, method=cv2.RANSAC, ransacReprojThreshold=reproj_thresh
        )
        if not _valid_affine(matrix) or mask is None:
            break
        inlier_mask = mask.ravel().astype(bool)
        inlier_count = int(inlier_mask.sum())
        if inlier_count < min_inliers:
            break

        inlier_ratio = inlier_count / max(1, len(rem_idx))
        if inlier_ratio < 0.25 and not (inlier_count >= 30 and inlier_ratio >= 0.15):
            break

        a_in = a_rem[inlier_mask].copy()
        b_in = b_rem[inlier_mask].copy()

        # Require spatially distinct inliers (not multiple SIFT orientations stacked on a few corners/letters).
        distinct_a = len(np.unique(np.round(a_in / 4.0).astype(np.int32), axis=0))
        distinct_b = len(np.unique(np.round(b_in / 4.0).astype(np.int32), axis=0))
        if min(distinct_a, distinct_b) < min_inliers:
            remaining[rem_idx[inlier_mask]] = False
            continue

        # Check mean reprojection error and spatial span.
        pred = (b_in @ matrix[:, :2].T) + matrix[:, 2]
        reproj_err = np.linalg.norm(pred - a_in, axis=1)
        if float(reproj_err.mean()) > reproj_thresh * 0.85:
            break

        if min(float(np.ptp(a_in, axis=0).min()), float(np.ptp(b_in, axis=0).min())) < 20.0:
            # Peel these degenerate points and keep checking.
            remaining[rem_idx[inlier_mask]] = False
            continue

        b_disp = b_in.copy()
        if variant.startswith("mirror"):
            b_disp[:, 0] = width_b - 1 - b_disp[:, 0]

        box_a = bounds(a_in)
        box_b = bounds(b_disp)

        # Peel all remaining matches consistent with this affine model (within 5px).
        pred_all = (b_rem @ matrix[:, :2].T) + matrix[:, 2]
        consistent = np.linalg.norm(pred_all - a_rem, axis=1) <= max(5.0, reproj_thresh * 1.5)
        remaining[rem_idx[consistent | inlier_mask]] = False

        if max_self_iou is not None:
            if _box_iou(box_a, box_b) > max_self_iou:
                continue

        duplicate = False
        for prev_a, prev_b in seen_boxes:
            if _box_iou(box_a, prev_a) > 0.5 and _box_iou(box_b, prev_b) > 0.5:
                duplicate = True
                break
            if symmetric_dedup and _box_iou(box_a, prev_b) > 0.5 and _box_iou(box_b, prev_a) > 0.5:
                duplicate = True
                break
        if duplicate:
            continue

        seen_boxes.append((box_a, box_b))
        found.append(
            {
                "method": method,
                "score": float(inlier_count / max(1, len(rem_idx))),
                "left": box_a,
                "right": box_b,
                "transform": "affine",
                "variant": variant,
                "matrix": matrix.tolist(),
                "inliers": inlier_count,
                "points_a": a_in.tolist(),
                "points_b": b_disp.tolist(),
                "ratio_pass_count": total_good,
            }
        )
    return found


def shortlist_faiss(
    records: list[dict],
    features_list: list[dict],
    *,
    max_index_desc: int = 650,
    sim_thresh: float = 0.92,
    ratio: float = 0.72,
    min_score: float = 7.0,
    max_partners: int = 8,
) -> tuple[set[tuple[int, int]], dict[int, np.ndarray]]:
    """Build a FAISS inner-product index over identity RootSIFT descriptors and query all 4 variants with crowd filtering."""
    blocks = []
    owners = []
    photo_indices = []
    for i, feat in enumerate(features_list):
        if not feat.get("has_features", False):
            continue
        _pts, desc = feat["variants"]["identity"]
        if len(desc) < 10:
            continue
        block = np.ascontiguousarray(desc[:max_index_desc], dtype=np.float32)
        blocks.append(block)
        owners.append(np.full(len(block), i, dtype=np.int32))
        photo_indices.append(i)

    if len(photo_indices) < 2:
        return set(), {}

    matrix = np.vstack(blocks)
    owner_arr = np.concatenate(owners)
    total_desc = len(matrix)
    num_photo = len(photo_indices)
    max_crowd = max(5, int(0.05 * num_photo))

    if total_desc <= 50_000:
        index = faiss.IndexFlatIP(128)
    else:
        index = faiss.IndexHNSWFlat(128, 16, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 40
        index.hnsw.efSearch = 32
    index.add(matrix)

    k = min(max(12, max_crowd + 2), 24, total_desc)
    ratio_sq = ratio * ratio
    pairs: set[tuple[int, int]] = set()
    df_stats: dict[int, np.ndarray] = {}

    for i in photo_indices:
        feat = features_list[i]
        best_votes: Counter[int] = Counter()
        id_desc_len = len(feat["variants"]["identity"][1])
        df_arr = np.zeros(id_desc_len, dtype=np.int32)

        q_blocks = []
        q_slices = []
        offset = 0
        for name in VARIANTS:
            _pts, desc = feat["variants"][name]
            if len(desc) < 10:
                continue
            q = np.ascontiguousarray(desc[:max_index_desc], dtype=np.float32)
            q_blocks.append(q)
            q_slices.append((name, offset, offset + len(q)))
            offset += len(q)

        if not q_blocks:
            df_stats[i] = df_arr
            continue

        q_all = np.vstack(q_blocks)
        sims_all, ids_all = index.search(q_all, k)

        for name, start, end in q_slices:
            sims = sims_all[start:end]
            ids = ids_all[start:end]
            d_sq = np.maximum(0.0, 2.0 - 2.0 * sims)
            bg_d_sq = d_sq[:, -1:]
            valid_mask = (ids >= 0) & (sims >= sim_thresh) & (d_sq < ratio_sq * bg_d_sq)
            if not valid_mask.any():
                continue
            hit_owners = np.where(valid_mask, owner_arr[np.maximum(ids, 0)], -1)
            non_self = valid_mask & (hit_owners != i)
            active_rows = np.flatnonzero(non_self.any(axis=1))
            var_votes: Counter[int] = Counter()
            for row_idx in active_rows:
                other_imgs = set(hit_owners[row_idx][non_self[row_idx]].tolist())
                df = len(other_imgs)
                if name == "identity":
                    df_arr[row_idx] = df
                if 0 < df <= max_crowd:
                    weight = 1.0 / math.log(2.0 + df)
                    for other in other_imgs:
                        var_votes[other] += weight
            for other, score in var_votes.items():
                if score > best_votes[other]:
                    best_votes[other] = score

        df_stats[i] = df_arr
        for other, score in best_votes.most_common(max_partners):
            if score >= min_score:
                pairs.add((i, other) if i < other else (other, i))

    return pairs, df_stats


@functools.lru_cache(maxsize=16)
def _load_gray_cached(path: str) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            return np.ascontiguousarray(np.asarray(im.convert("L")), dtype=np.uint8)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _load_gray_for_feat(feat: dict) -> np.ndarray | None:
    arr = feat.get("gray")
    if arr is not None:
        return _to_gray_array(arr)
    path = feat.get("path")
    if not path:
        return None
    return _load_gray_cached(str(path))


def _patch_is_bio_texture(arr: np.ndarray, x: float, y: float, radius: int = 16) -> bool:
    """Return True if the local patch around (x, y) has continuous-tone photo/biological texture
    rather than flat vector graphics, chart axes, schematic icons, or text on solid backgrounds."""
    h, w = arr.shape
    ix, iy = int(round(x)), int(round(y))
    x0, x1 = max(0, ix - radius), min(w, ix + radius)
    y0, y1 = max(0, iy - radius), min(h, iy + radius)
    patch = arr[y0:y1, x0:x1]
    if patch.shape[0] < 12 or patch.shape[1] < 12:
        return False

    p16 = patch.astype(np.int16)
    dx = np.abs(np.diff(p16, axis=1))[:-1, :]
    dy = np.abs(np.diff(p16, axis=0))[:, :-1]
    grad = dx + dy

    flat = float((grad <= 2).mean())
    soft = float(((grad >= 3) & (grad <= 40)).mean())
    active = float((grad >= 3).mean())
    soft_ratio = soft / max(1e-6, active)

    h64, _ = np.histogram(patch, bins=64, range=(0, 256))
    ent = _shannon_entropy(h64)

    h32, _ = np.histogram(patch, bins=32, range=(0, 256))
    top2 = float(np.sort(h32)[-2:].sum() / patch.size)

    return bool(
        (ent >= 3.8 and flat < 0.55 and top2 < 0.65)
        or (flat < 0.72 and top2 < 0.80 and ent >= 2.5 and soft >= 0.14 and soft_ratio >= 0.62)
    )


def _region_has_photo_texture(
    arr_a: np.ndarray | None,
    arr_b: np.ndarray | None,
    region: dict,
    *,
    min_inliers: int = 12,
    min_bio_ratio: float = 0.40,
) -> bool:
    """Guard against chart/axis/text/icon matches inside composite figures by verifying local photo texture at inliers."""
    if arr_a is None or arr_b is None:
        return True
    pts_a = region.get("points_a") or ()
    pts_b = region.get("points_b") or ()
    total = min(len(pts_a), len(pts_b))
    if total == 0:
        return False
    min_bio = max(6, min(10, min_inliers))
    bio_hits = 0
    for (xa, ya), (xb, yb) in zip(pts_a, pts_b):
        if _patch_is_bio_texture(arr_a, xa, ya) and _patch_is_bio_texture(arr_b, xb, yb):
            bio_hits += 1
    return bio_hits >= min_bio and (bio_hits / total) >= min_bio_ratio


def compare_cached(
    feat_a: dict,
    feat_b: dict,
    *,
    df_a: np.ndarray | None = None,
    max_crowd: int | None = None,
    min_inliers: int = 12,
    max_regions: int = 3,
    ratio: float = 0.72,
    reproj_thresh: float = 3.0,
    check_region_texture: bool = True,
) -> list[dict]:
    """Compare two pre-extracted feature dicts across all 4 variants with multi-region RANSAC peeling."""
    if not feat_a.get("has_features") or not feat_b.get("has_features"):
        return []
    pts_a, desc_a = feat_a["variants"]["identity"]
    if len(pts_a) < min_inliers:
        return []

    if df_a is not None and max_crowd is not None and len(df_a) == len(desc_a):
        valid_a_mask = df_a <= max_crowd
        if int(valid_a_mask.sum()) >= min_inliers:
            pts_a = pts_a[valid_a_mask]
            desc_a = desc_a[valid_a_mask]

    desc_a_c = np.ascontiguousarray(desc_a, dtype=np.float32)
    q_blocks = []
    q_meta = []
    offset = 0
    for name in VARIANTS:
        pts_b, desc_b = feat_b["variants"][name]
        if len(pts_b) < min_inliers:
            continue
        q_blocks.append(np.ascontiguousarray(desc_b, dtype=np.float32))
        q_meta.append((name, pts_b, offset, offset + len(desc_b)))
        offset += len(desc_b)

    if not q_blocks:
        return []

    # Single batched FAISS SIMD top-2 search across all 4 variants.
    sims_all, ids_all = faiss.knn(np.vstack(q_blocks), desc_a_c, 2, metric=faiss.METRIC_INNER_PRODUCT)
    ratio_sq = ratio * ratio

    all_regions: list[dict] = []
    seen_boxes: list[tuple[list[int], list[int]]] = []
    width_b = feat_b["width"]

    for name, pts_b, start, end in q_meta:
        sims = sims_all[start:end]
        ids = ids_all[start:end]
        d1_sq = np.maximum(0.0, 2.0 - 2.0 * sims[:, 0])
        d2_sq = np.maximum(0.0, 2.0 - 2.0 * sims[:, 1])
        keep = (sims[:, 0] > 0.5) & (d1_sq < ratio_sq * d2_sq)
        idx_b = np.flatnonzero(keep)
        if len(idx_b) < min_inliers:
            continue
        idx_a = ids[idx_b, 0]
        regions = _peel_ransac(
            pts_a[idx_a],
            pts_b[idx_b],
            variant=name,
            width_b=width_b,
            method="RootSIFT",
            min_inliers=min_inliers,
            max_regions=max_regions,
            reproj_thresh=reproj_thresh,
            existing_boxes=seen_boxes,
        )
        for reg in regions:
            seen_boxes.append((reg["left"], reg["right"]))
            all_regions.append(reg)

    if check_region_texture and all_regions:
        arr_a = _load_gray_for_feat(feat_a)
        arr_b = _load_gray_for_feat(feat_b)
        all_regions = [
            reg
            for reg in all_regions
            if _region_has_photo_texture(arr_a, arr_b, reg, min_inliers=min_inliers)
        ]

    all_regions.sort(key=lambda r: r["inliers"], reverse=True)
    return all_regions[:max_regions]


def detect_copy_move(
    feat: dict,
    *,
    min_inliers: int = 12,
    max_regions: int = 3,
    min_dist: float = 24.0,
    ratio: float = 0.72,
    reproj_thresh: float = 3.0,
    max_iou: float = 0.7,
    check_region_texture: bool = True,
) -> list[dict]:
    """Detect within-figure duplicated regions across identity, mirror, invert, and mirror-invert."""
    if not feat.get("has_features"):
        return []
    pts_a, desc_a = feat["variants"]["identity"]
    if len(pts_a) < min_inliers:
        return []

    width = feat["width"]
    min_dist_sq = min_dist * min_dist
    all_regions: list[dict] = []
    seen_boxes: list[tuple[list[int], list[int]]] = []

    for name in VARIANTS:
        pts_b, desc_b = feat["variants"][name]
        if len(pts_b) < min_inliers:
            continue
        pts_b_orig = pts_b.copy()
        if name.startswith("mirror"):
            pts_b_orig[:, 0] = width - 1 - pts_b_orig[:, 0]

        # Pairwise squared spatial distance in original image coordinates via BLAS.
        a2 = (pts_a * pts_a).sum(axis=1)
        b2 = (pts_b_orig * pts_b_orig).sum(axis=1)
        dist_sq = b2[:, None] + a2[None, :] - 2.0 * (pts_b_orig @ pts_a.T)

        sim = desc_b @ desc_a.T
        sim[dist_sq < min_dist_sq] = -1.0

        if sim.shape[1] < 2:
            continue
        top2 = np.argpartition(sim, -2, axis=1)[:, -2:]
        rows = np.arange(len(desc_b))
        s0 = sim[rows, top2[:, 0]]
        s1 = sim[rows, top2[:, 1]]
        swap = s1 > s0
        best_idx = np.where(swap, top2[:, 1], top2[:, 0])
        best_sim = np.where(swap, s1, s0)
        second_sim = np.where(swap, s0, s1)

        d1_sq = np.maximum(0.0, 2.0 - 2.0 * best_sim)
        d2_sq = np.maximum(0.0, 2.0 - 2.0 * second_sim)
        keep = (best_sim > 0.5) & (d1_sq < (ratio * ratio) * d2_sq)
        idx_b = rows[keep]
        idx_a = best_idx[keep]
        if len(idx_b) < min_inliers:
            continue

        regions = _peel_ransac(
            pts_a[idx_a],
            pts_b[idx_b],
            variant=name,
            width_b=width,
            method="RootSIFT-copymove",
            min_inliers=min_inliers,
            max_regions=max_regions,
            reproj_thresh=reproj_thresh,
            max_self_iou=max_iou,
            symmetric_dedup=True,
            existing_boxes=seen_boxes,
        )
        for reg in regions:
            seen_boxes.append((reg["left"], reg["right"]))
            all_regions.append(reg)

    if check_region_texture and all_regions:
        arr = _load_gray_for_feat(feat)
        all_regions = [
            reg
            for reg in all_regions
            if _region_has_photo_texture(arr, arr, reg, min_inliers=min_inliers)
        ]

    all_regions.sort(key=lambda r: r["inliers"], reverse=True)
    return all_regions[:max_regions]


def compare(path, image, cache=None):
    """Backward-compatible single-region pairwise RootSIFT comparison."""
    feat_a = extract_features(path, use_mask=False, photo_filter=False)
    if cache is None or "_feat_b" not in cache:
        gray = image.convert("L")
        orig_w, orig_h = gray.size
        arr = np.ascontiguousarray(np.asarray(gray), dtype=np.uint8)
        arr_mir = np.ascontiguousarray(arr[:, ::-1])
        arr_inv = np.ascontiguousarray(255 - arr)
        arr_mir_inv = np.ascontiguousarray(255 - arr_mir)
        feat_b = {
            "gray": arr,
            "width": orig_w,
            "height": orig_h,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "is_photo": True,
            "has_features": True,
            "photo_metrics": {"is_photo": True, "score": 1.0, "reason": "ok"},
            "variants": {
                "identity": _rootsift_from_array(arr, None, 2500, 1.0, 1.0),
                "mirror": _rootsift_from_array(arr_mir, None, 2500, 1.0, 1.0),
                "invert": _rootsift_from_array(arr_inv, None, 2500, 1.0, 1.0),
                "mirror-invert": _rootsift_from_array(arr_mir_inv, None, 2500, 1.0, 1.0),
            },
        }
        if cache is not None:
            cache["_feat_b"] = feat_b
    else:
        feat_b = cache["_feat_b"]

    regions = compare_cached(feat_a, feat_b, min_inliers=10, max_regions=1)
    return regions[0] if regions else None


def shortlist(records, *, cache_dir=None, photo_filter=True, workers=None):
    """Backward-compatible shortlist wrapper returning candidate (i, j) pairs."""
    fc = FeatureCache(cache_dir=cache_dir, workers=workers)
    feats, _stats = fc.get_many(records, photo_filter=photo_filter)
    pairs, _df = shortlist_faiss(records, feats)
    return pairs
