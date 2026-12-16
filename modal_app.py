"""Modal 1.x distributed scale-out pipeline for cancer-errors image forensics.

Stages:
  1. download_paper_batch   — Distributed PMC AWS S3 acquisition into /vol/corpora/<cohort>/
  2. extract_features_batch — Distributed 4-variant RootSIFT extraction into /vol/cache/<cohort>/
  3. screen_cohort          — 16-vCPU FAISS shortlist + parallel RANSAC + copy-move + report bundle
  4. main (local_entrypoint)— Orchestrates fan-out, volume persistence, and local bundle download
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

APP_DIR = Path(__file__).resolve().parent
VOLUME_NAME = "cancer-errors-vol"
VOLUME_MOUNT = "/vol"
MAX_INLINE_BUNDLE_BYTES = 50 * 1024 * 1024  # 50 MiB

app = modal.App("cancer-errors")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "Pillow>=11",
        "numpy>=2.0",
        "opencv-python-headless>=4.10",
        "faiss-cpu>=1.9",
        "requests>=2.32",
    )
    .add_local_file(str(APP_DIR / "acquire.py"), "/root/acquire.py")
    .add_local_file(str(APP_DIR / "pmc.py"), "/root/pmc.py")
    .add_local_file(str(APP_DIR / "geometry.py"), "/root/geometry.py")
    .add_local_file(str(APP_DIR / "audit.py"), "/root/audit.py")
    .add_local_file(str(APP_DIR / "report.py"), "/root/report.py")
    .add_local_file(str(APP_DIR / "trail.py"), "/root/trail.py")
)


def _ensure_root_on_path() -> None:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")


def chunk_list(items: list, batch_size: int) -> list[list]:
    """Split a list into contiguous chunks of at most batch_size."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def choose_batch_size(
    total_items: int,
    *,
    default_batch_size: int = 12,
    max_containers: int = 32,
) -> int:
    """Choose a balanced batch size that fans out across containers without over-sharding."""
    if total_items <= 1:
        return 1
    if total_items <= default_batch_size * 2:
        return max(1, math.ceil(total_items / min(4, total_items)))
    return max(default_batch_size, math.ceil(total_items / max_containers))


def load_cohort_papers(cohort_file: str | Path, limit: int = 0) -> list[dict]:
    """Load cohort paper dicts (or PMCID list) using pmc.load_pmcids_file."""
    import pmc

    entries = pmc.load_pmcids_file(cohort_file)
    if limit and limit > 0:
        entries = entries[:limit]
    papers: list[dict] = []
    for num_id, meta in entries:
        if isinstance(meta, dict):
            item = dict(meta)
            item.setdefault("pmcid", f"PMC{num_id}")
        else:
            item = {"pmcid": f"PMC{num_id}"}
        papers.append(item)
    return papers


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_candidate_row(
    rec_a: dict,
    rec_b: dict,
    method: str,
    score: float,
    left,
    right,
    transform: str,
    **extra,
) -> dict:
    """Construct a review candidate row matching audit.py / report.py schema."""
    box_a = list(left)
    box_b = list(right)
    key = [(r["paper"], r["file"], r["sha256"]) for r in (rec_a, rec_b)]
    uid = _sha256_bytes(json.dumps([key, method, box_a, box_b, transform]).encode())[:24]
    row = {
        "id": uid,
        "a": rec_a,
        "b": rec_b,
        "method": method,
        "score": float(score),
        "box_a": box_a,
        "box_b": box_b,
        "transform": transform,
        "status": "pending",
        "notes": [],
        **extra,
    }
    return row


def _record_risk_score(rec: dict) -> float:
    score = 0.0
    if rec.get("has_retraction") or rec.get("retracted"):
        score += 50.0
    if rec.get("has_expression_of_concern"):
        score += 35.0
    if rec.get("correction_mentions_figure"):
        score += 25.0
    if rec.get("has_correction"):
        score += 10.0
    priority = rec.get("priority_score")
    if isinstance(priority, (int, float)):
        score += float(priority)
    return score


def _record_citations(rec: dict) -> int:
    c1 = rec.get("cited_by_count")
    c2 = rec.get("crossref_cited_by_count")
    vals = [int(v) for v in (c1, c2) if isinstance(v, (int, float))]
    return max(vals) if vals else 0


def candidate_sort_key(row: dict) -> tuple:
    """Sort key prioritizing cross-paper matches, high inliers, risk signals, and citations."""
    rec_a = row.get("a") or {}
    rec_b = row.get("b") or {}
    is_cross_paper = 1 if (rec_a.get("paper") != rec_b.get("paper")) else 0

    method = row.get("method", "")
    if "inliers" in row and isinstance(row["inliers"], (int, float)):
        effective_inliers = int(row["inliers"])
    elif method == "gray-sha256":
        effective_inliers = 1000
    elif method == "dhash-rms":
        effective_inliers = 500
    else:
        effective_inliers = 0

    risk = max(_record_risk_score(rec_a), _record_risk_score(rec_b))
    citations = max(_record_citations(rec_a), _record_citations(rec_b))
    score = float(row.get("score") or 0.0)
    return (is_cross_paper, effective_inliers, risk, citations, score)


def dedupe_and_sort_candidates(rows: list[dict]) -> list[dict]:
    """Deduplicate candidate rows by id and sort highest-priority matches first."""
    deduped: dict[str, dict] = {}
    for row in rows:
        uid = row["id"]
        if uid not in deduped:
            deduped[uid] = row
    return sorted(
        deduped.values(),
        key=lambda r: (candidate_sort_key(r), r["id"]),
        reverse=True,
    )


def pack_results_bundle(results_dir: Path, bundle_path: Path) -> bytes:
    """Pack results_dir contents (excluding bundle_path itself) into a .tar.gz file."""
    buf = io.BytesIO()
    bundle_resolved = bundle_path.resolve()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(results_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.resolve() == bundle_resolved:
                continue
            arcname = path.relative_to(results_dir).as_posix()
            tar.add(path, arcname=arcname)
    data = buf.getvalue()
    bundle_path.write_bytes(data)
    return data


def extract_results_bundle(bundle_bytes: bytes, out_dir: str | Path) -> Path:
    """Extract a review_bundle.tar.gz payload safely into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tar:
        tar.extractall(out_path, filter="data")
    return out_path


@app.function(
    image=image,
    volumes={VOLUME_MOUNT: vol},
    cpu=2,
    memory=2048,
    timeout=600,
    max_containers=32,
)
def download_paper_batch(
    paper_batch: list[dict],
    cohort_name: str,
    allow_nc: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Stage 1: Download a batch of PMC papers from AWS S3 into /vol/corpora/<cohort_name>/."""
    _ensure_root_on_path()
    import pmc

    vol.reload()
    corpus_dir = Path(VOLUME_MOUNT) / "corpora" / cohort_name
    corpus_dir.mkdir(parents=True, exist_ok=True)

    # Keep RECEIPTS disabled inside parallel containers to avoid shared-file lock contention.
    pmc.RECEIPTS = None

    def _collect_one(item: dict) -> tuple[dict, list[dict]]:
        uid = item.get("pmcid") or item.get("id")
        return pmc.collect(corpus_dir, uid, allow_nc=allow_nc, extra_meta=item)

    papers: list[dict] = []
    manifest_rows: list[dict] = []
    workers = min(4, max(1, len(paper_batch)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for paper, rows in pool.map(_collect_one, paper_batch):
            papers.append(paper)
            manifest_rows.extend(rows)

    vol.commit()
    return papers, manifest_rows


@app.function(
    image=image,
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=4096,
    timeout=600,
    max_containers=32,
)
def extract_features_batch(
    manifest_batch: list[dict],
    cohort_name: str,
    photo_filter: bool = True,
) -> dict:
    """Stage 2: Extract 4-variant RootSIFT features for a batch of manifest records."""
    _ensure_root_on_path()
    from PIL import Image

    import geometry

    vol.reload()
    corpus_dir = Path(VOLUME_MOUNT) / "corpora" / cohort_name
    cache_dir = Path(VOLUME_MOUNT) / "cache" / cohort_name
    cache_dir.mkdir(parents=True, exist_ok=True)

    valid_records: list[dict] = []
    errors: list[str] = []
    sha256_map: dict[str, str] = {}

    for entry in manifest_batch:
        rel_file = entry.get("file", "")
        try:
            path = (corpus_dir / rel_file).resolve()
            path.relative_to(corpus_dir.resolve())
            if not path.is_file():
                raise FileNotFoundError(f"Missing image file: {rel_file}")
            with Image.open(path) as im:
                im.load()
            sha = entry.get("sha256") or _sha256_bytes(path.read_bytes())
            sha256_map[rel_file] = sha
            valid_records.append(
                dict({"caption": "", "modality": "unknown", "url": ""}, **entry)
                | {
                    "file": str(path),
                    "sha256": sha,
                    "paper": str(entry["paper"]),
                }
            )
        except (OSError, ValueError, KeyError, Image.DecompressionBombError) as exc:
            errors.append(f"{rel_file}: {exc}")

    if valid_records:
        cache = geometry.FeatureCache(cache_dir=cache_dir, workers=4)
        _feats, feat_stats = cache.get_many(valid_records, photo_filter=photo_filter)
    else:
        feat_stats = {
            "total": 0,
            "cache_hits": 0,
            "extracted": 0,
            "photo_passed": 0,
            "photo_skipped": 0,
        }

    vol.commit()
    return {
        "total": len(manifest_batch),
        "valid": len(valid_records),
        "extracted": feat_stats["extracted"],
        "cached": feat_stats["cache_hits"],
        "photo_passed": feat_stats["photo_passed"],
        "photo_skipped": feat_stats["photo_skipped"],
        "errors": errors,
        "sha256_map": sha256_map,
    }


@app.function(
    image=image,
    volumes={VOLUME_MOUNT: vol},
    cpu=32,
    memory=65536,
    timeout=3600,
)
def screen_cohort(
    cohort_name: str,
    manifest_rows: list[dict] | None = None,
    photo_filter: bool = True,
    copy_move: bool = True,
) -> dict:
    """Stage 3: FAISS shortlist + parallel RANSAC + copy-move + report bundle on 16 vCPUs."""
    _ensure_root_on_path()
    import cv2
    import faiss
    from PIL import Image, ImageChops, ImageStat

    import audit
    import geometry
    import report

    t0 = time.perf_counter()
    vol.reload()

    corpus_dir = Path(VOLUME_MOUNT) / "corpora" / cohort_name
    cache_dir = Path(VOLUME_MOUNT) / "cache" / cohort_name
    results_dir = Path(VOLUME_MOUNT) / "results" / cohort_name
    results_dir.mkdir(parents=True, exist_ok=True)

    if manifest_rows is None:
        manifest_path = corpus_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found at {manifest_path}")
        manifest_rows = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Resolve image paths and ensure sha256 on every valid record (parallel over network volume).
    corpus_resolved = corpus_dir.resolve()

    def _resolve_one(entry: dict) -> tuple[dict | None, str | None]:
        rel_file = entry.get("file", "")
        try:
            path = (corpus_dir / rel_file).resolve()
            path.relative_to(corpus_resolved)
            if not path.is_file():
                raise FileNotFoundError(f"Missing image file: {rel_file}")
            sha = entry.get("sha256") or _sha256_bytes(path.read_bytes())
            return (
                dict({"caption": "", "modality": "unknown", "url": ""}, **entry)
                | {
                    "file": str(path),
                    "sha256": sha,
                    "paper": str(entry["paper"]),
                },
                None,
            )
        except (OSError, ValueError, KeyError) as exc:
            return None, f"{rel_file}: {exc}"

    records: list[dict] = []
    load_errors: list[str] = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        for rec, err in pool.map(_resolve_one, manifest_rows):
            if rec is not None:
                records.append(rec)
            elif err is not None:
                load_errors.append(err)

    (results_dir / "coverage.json").write_text(
        json.dumps({"images": len(records), "errors": load_errors}, indent=2),
        encoding="utf-8",
    )

    # 3a. Load all cached features with bounded threads (never fork ProcessPool inside Modal Stage 3!).
    t_feat_start = time.perf_counter()
    print(f"  [3a] Loading cached features for {len(records)} images...", flush=True)
    cache = geometry.FeatureCache(cache_dir=cache_dir, workers=1)
    feats: list[dict] = []
    hits = 0
    missing = 0

    def _load_one(rec: dict) -> dict | None:
        cached = cache.load(rec["sha256"])
        if cached is not None:
            cached["path"] = rec["file"]
            return cached
        return None

    loaded_records: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, (rec, feat) in enumerate(zip(records, pool.map(_load_one, records)), 1):
            if feat is not None:
                loaded_records.append(rec)
                feats.append(feat)
                hits += 1
            else:
                missing += 1
            if idx % 1000 == 0 or idx == len(records):
                print(
                    f"  [3a] Progress: {idx}/{len(records)} loaded ({hits} hits, {missing} missing) in {time.perf_counter() - t_feat_start:.1f}s",
                    flush=True,
                )
    records = loaded_records
    skipped = sum(1 for f in feats if photo_filter and not f.get("is_photo", True))
    feat_stats = {
        "total": len(records),
        "cache_hits": hits,
        "extracted": 0,
        "missing_skipped": missing,
        "photo_passed": len(records) - skipped,
        "photo_skipped": skipped,
    }
    t_feat = time.perf_counter() - t_feat_start
    print(f"  [3a] Loaded in {t_feat:.2f}s | {feat_stats}", flush=True)

    # 3b. Zero-I/O exact file SHA-256 duplicate check (RootSIFT 4-variant handles mirror/invert/crop).
    t_hash_start = time.perf_counter()
    candidates_list: list[dict] = []
    exact_whole_pairs: set[tuple[int, int]] = set()
    sha_seen: dict[str, list[int]] = defaultdict(list)

    for j, rec in enumerate(records):
        sha = rec["sha256"]
        w, h = feats[j].get("size", (0, 0))
        full = [0, 0, int(w), int(h)]
        for i in sha_seen.get(sha, ()):
            pair = (i, j) if i < j else (j, i)
            if pair not in exact_whole_pairs:
                exact_whole_pairs.add(pair)
                w_a, h_a = feats[i].get("size", (0, 0))
                candidates_list.append(
                    make_candidate_row(
                        records[i],
                        records[j],
                        "exact-sha256",
                        1.0,
                        [0, 0, int(w_a), int(h_a)],
                        full,
                        "identity",
                    )
                )
        sha_seen[sha].append(j)
    t_hash = time.perf_counter() - t_hash_start
    print(
        f"  [3b] Exact SHA-256 check in {t_hash:.2f}s | exact_pairs={len(exact_whole_pairs)}",
        flush=True,
    )

    # 3c. FAISS 4-variant shortlist with crowd filter.
    t_faiss_start = time.perf_counter()
    faiss.omp_set_num_threads(32)
    shortlist_pairs, df_stats = geometry.shortlist_faiss(records, feats)
    t_faiss = time.perf_counter() - t_faiss_start
    print(
        f"  [3c] FAISS shortlist in {t_faiss:.2f}s | shortlist_pairs={len(shortlist_pairs)}",
        flush=True,
    )

    # 3d. Parallel RANSAC verification across shortlisted pairs on 32 vCPUs.
    t_ransac_start = time.perf_counter()
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(1)
    max_crowd = max(5, int(0.05 * max(1, feat_stats["photo_passed"])))
    pairs_to_check = [
        (i, j) for (i, j) in sorted(shortlist_pairs) if (i, j) not in exact_whole_pairs
    ]

    def _compare_pair(pair: tuple[int, int]) -> list[dict]:
        i, j = pair
        regions = geometry.compare_cached(
            feats[i],
            feats[j],
            df_a=df_stats.get(i),
            max_crowd=max_crowd if df_stats else None,
        )
        out_rows = []
        for reg in regions:
            reg_copy = dict(reg)
            method = reg_copy.pop("method")
            score = reg_copy.pop("score")
            left = reg_copy.pop("left")
            right = reg_copy.pop("right")
            transform = reg_copy.pop("transform")
            out_rows.append(
                make_candidate_row(
                    records[i], records[j], method, score, left, right, transform, **reg_copy
                )
            )
        return out_rows

    if pairs_to_check:
        with ThreadPoolExecutor(max_workers=32) as pool:
            for pair_rows in pool.map(_compare_pair, pairs_to_check):
                candidates_list.extend(pair_rows)
    t_ransac = time.perf_counter() - t_ransac_start
    print(
        f"  [3d] Parallel RANSAC ({len(pairs_to_check)} pairs) in {t_ransac:.2f}s | hits_so_far={len(candidates_list)}",
        flush=True,
    )

    # 3e. Parallel within-figure copy-move detection across all photo-like images.
    t_cm_start = time.perf_counter()
    photo_indices = [i for i, f in enumerate(feats) if f.get("has_features")]

    def _copy_move_one(idx: int) -> list[dict]:
        regions = geometry.detect_copy_move(feats[idx])
        out_rows = []
        for reg in regions:
            reg_copy = dict(reg)
            method = reg_copy.pop("method")
            score = reg_copy.pop("score")
            left = reg_copy.pop("left")
            right = reg_copy.pop("right")
            transform = reg_copy.pop("transform")
            out_rows.append(
                make_candidate_row(
                    records[idx],
                    records[idx],
                    method,
                    score,
                    left,
                    right,
                    transform,
                    **reg_copy,
                )
            )
        return out_rows

    if copy_move and photo_indices:
        with ThreadPoolExecutor(max_workers=32) as pool:
            for cm_rows in pool.map(_copy_move_one, photo_indices):
                candidates_list.extend(cm_rows)
    t_cm = time.perf_counter() - t_cm_start
    print(
        f"  [3e] Copy-move ({len(photo_indices)} imgs) in {t_cm:.2f}s | hits_so_far={len(candidates_list)}",
        flush=True,
    )

    # 3f. Deduplicate, prioritize, and render report workbench.
    t_rep_start = time.perf_counter()
    rows = dedupe_and_sort_candidates(candidates_list)
    report.export(rows, results_dir)

    cross_paper_count = sum(1 for r in rows if r["a"]["paper"] != r["b"]["paper"])
    within_paper_count = len(rows) - cross_paper_count
    copy_move_count = sum(1 for r in rows if r.get("method") == "RootSIFT-copymove")

    summary = {
        "cohort_name": cohort_name,
        "images_total": len(records),
        "load_errors": len(load_errors),
        "feature_stats": feat_stats,
        "shortlist_pairs": len(shortlist_pairs),
        "pairs_verified": len(pairs_to_check),
        "photo_images_checked_copy_move": len(photo_indices) if copy_move else 0,
        "candidates_total": len(rows),
        "candidates_cross_paper": cross_paper_count,
        "candidates_within_paper": within_paper_count,
        "candidates_copy_move": copy_move_count,
        "timings_sec": {
            "load_features": round(t_feat, 2),
            "whole_image_hash": round(t_hash, 2),
            "faiss_shortlist": round(t_faiss, 2),
            "parallel_ransac": round(t_ransac, 2),
            "parallel_copy_move": round(t_cm, 2),
            "report_export": 0.0,
            "total": 0.0,
        },
    }
    t_rep = time.perf_counter() - t_rep_start
    summary["timings_sec"]["report_export"] = round(t_rep, 2)
    summary["timings_sec"]["total"] = round(time.perf_counter() - t0, 2)

    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    bundle_path = results_dir / "review_bundle.tar.gz"
    bundle_bytes = pack_results_bundle(results_dir, bundle_path)
    vol.commit()

    bundle_vol_path = f"results/{cohort_name}/review_bundle.tar.gz"
    return {
        "summary": summary,
        "bundle_size_bytes": len(bundle_bytes),
        "bundle_vol_path": bundle_vol_path,
        "bundle_bytes": (
            bundle_bytes if len(bundle_bytes) <= MAX_INLINE_BUNDLE_BYTES else None
        ),
    }


@app.local_entrypoint()
def main(
    cohort_file: str = "tier1/tier1_500.json",
    cohort_name: str = "tier1_500",
    limit: int = 0,
    out_dir: str = "tier1-review",
    skip_download: bool = False,
    skip_extract: bool = False,
):
    """Run the 3-stage distributed cancer-errors pipeline on Modal and download results locally."""
    t_total = time.perf_counter()
    print(f"=== Modal cancer-errors pipeline | cohort={cohort_name} ===")

    # Stage 1: Distributed PMC AWS S3 download
    if not skip_download:
        t1 = time.perf_counter()
        papers_in = load_cohort_papers(cohort_file, limit=limit)
        if not papers_in:
            raise SystemExit(f"No papers found in {cohort_file}")
        dl_batch_size = choose_batch_size(
            len(papers_in), default_batch_size=12, max_containers=32
        )
        paper_batches = chunk_list(papers_in, dl_batch_size)
        print(
            f"[Stage 1] Downloading {len(papers_in)} papers across "
            f"{len(paper_batches)} containers (batch_size={dl_batch_size})..."
        )

        all_papers: list[dict] = []
        manifest_rows: list[dict] = []
        for batch_papers, batch_rows in download_paper_batch.starmap(
            [(batch, cohort_name, True) for batch in paper_batches]
        ):
            all_papers.extend(batch_papers)
            manifest_rows.extend(batch_rows)

        # Persist consolidated papers.json and manifest.json to the Modal Volume.
        with vol.batch_upload(force=True) as upload:
            upload.put_file(
                io.BytesIO(json.dumps(all_papers, indent=2).encode("utf-8")),
                f"corpora/{cohort_name}/papers.json",
            )
            upload.put_file(
                io.BytesIO(json.dumps(manifest_rows, indent=2).encode("utf-8")),
                f"corpora/{cohort_name}/manifest.json",
            )

        status_counts: dict[str, int] = defaultdict(int)
        for p in all_papers:
            status_counts[p.get("status", "unknown")] += 1
        print(
            f"[Stage 1] Done in {time.perf_counter() - t1:.2f}s | "
            f"papers={len(all_papers)} ({dict(status_counts)}) | "
            f"images={len(manifest_rows)}"
        )
    else:
        t1 = time.perf_counter()
        raw = b"".join(vol.read_file(f"corpora/{cohort_name}/manifest.json"))
        manifest_rows = json.loads(raw.decode("utf-8"))
        print(
            f"[Stage 1] Skipped download; loaded {len(manifest_rows)} manifest rows "
            f"from volume in {time.perf_counter() - t1:.2f}s"
        )

    if not manifest_rows:
        raise SystemExit("No images downloaded; aborting before feature extraction.")

    # Stage 2: Distributed 4-variant RootSIFT extraction
    if not skip_extract:
        t2 = time.perf_counter()
        feat_batch_size = choose_batch_size(
            len(manifest_rows), default_batch_size=32, max_containers=32
        )
        manifest_batches = chunk_list(manifest_rows, feat_batch_size)
        print(
            f"[Stage 2] Extracting 4-variant RootSIFT for {len(manifest_rows)} images across "
            f"{len(manifest_batches)} containers (batch_size={feat_batch_size})..."
        )

        agg_stats = {
            "extracted": 0,
            "cached": 0,
            "photo_passed": 0,
            "photo_skipped": 0,
            "errors": 0,
        }
        sha256_map: dict[str, str] = {}
        for batch_stat in extract_features_batch.starmap(
            [(batch, cohort_name, True) for batch in manifest_batches]
        ):
            agg_stats["extracted"] += batch_stat["extracted"]
            agg_stats["cached"] += batch_stat["cached"]
            agg_stats["photo_passed"] += batch_stat["photo_passed"]
            agg_stats["photo_skipped"] += batch_stat["photo_skipped"]
            agg_stats["errors"] += len(batch_stat["errors"])
            sha256_map.update(batch_stat.get("sha256_map") or {})

        # Attach sha256 to manifest_rows and persist so future --skip-extract runs do zero hashing.
        for row in manifest_rows:
            sha = sha256_map.get(row.get("file", ""))
            if sha:
                row["sha256"] = sha
        with vol.batch_upload(force=True) as upload:
            upload.put_file(
                io.BytesIO(json.dumps(manifest_rows, indent=2).encode("utf-8")),
                f"corpora/{cohort_name}/manifest.json",
            )

        print(
            f"[Stage 2] Done in {time.perf_counter() - t2:.2f}s | "
            f"extracted={agg_stats['extracted']} cached={agg_stats['cached']} "
            f"photo_passed={agg_stats['photo_passed']} photo_skipped={agg_stats['photo_skipped']} "
            f"errors={agg_stats['errors']}"
        )
    else:
        print(f"[Stage 2] Skipped extraction; using cached features on volume for {len(manifest_rows)} images.")

    # Stage 3: FAISS shortlist + parallel RANSAC + copy-move + report
    t3 = time.perf_counter()
    print(f"[Stage 3] Screening {len(manifest_rows)} images on 16-vCPU container...")
    result = screen_cohort.remote(cohort_name, manifest_rows, True, True)
    summary = result["summary"]
    t3_elapsed = time.perf_counter() - t3
    print(
        f"[Stage 3] Done in {t3_elapsed:.2f}s | "
        f"shortlist_pairs={summary['shortlist_pairs']} | "
        f"candidates={summary['candidates_total']} "
        f"(cross_paper={summary['candidates_cross_paper']}, "
        f"within_paper={summary['candidates_within_paper']}, "
        f"copy_move={summary['candidates_copy_move']})"
    )
    print(f"          Stage 3 breakdown: {summary['timings_sec']}")

    # Download & extract review bundle locally
    t4 = time.perf_counter()
    bundle_bytes = result.get("bundle_bytes")
    if bundle_bytes is None:
        bundle_bytes = b"".join(vol.read_file(result["bundle_vol_path"]))
    out_path = extract_results_bundle(bundle_bytes, out_dir)
    print(
        f"[Output] Extracted {result['bundle_size_bytes'] / 1024:.1f} KiB bundle to "
        f"{out_path.resolve()} in {time.perf_counter() - t4:.2f}s"
    )
    print(
        f"=== Complete in {time.perf_counter() - t_total:.2f}s | "
        f"Review HTML: {(out_path / 'index.html').resolve()} ==="
    )
