"""Offline image screen and review ledger."""

import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageChops, ImageOps, ImageStat


def digest(data):
    return hashlib.sha256(data).hexdigest()


def variants(im):
    yield "identity", im
    yield "mirror", ImageOps.mirror(im)
    yield "invert", ImageOps.invert(im)
    yield "mirror-invert", ImageOps.invert(ImageOps.mirror(im))


def signature(im):
    small = im.resize((9, 8))
    pixels = small.tobytes()
    return sum((pixels[i] > pixels[i + 1]) << i for i in range(71) if i % 9 != 8)


def regions(im):
    yield (0, 0, *im.size)
    for x in range(0, im.width - 31, 32):
        for y in range(0, im.height - 31, 32):
            if im.size != (32, 32):
                yield x, y, x + 32, y + 32


def locate(source, patch):
    """Find a pixel-exact subimage using a central row as the anchor."""
    w, h = patch.size
    if (
        min(w, h) < 32
        or w > source.width
        or h > source.height
        or source.size == patch.size
    ):
        return None
    anchor = patch.crop((0, h // 2, w, h // 2 + 1)).tobytes()
    if len(set(anchor)) < 8:
        return None
    data = source.tobytes()
    start = 0
    for _ in range(32):
        offset = data.find(anchor, start)
        if offset < 0:
            break
        start = offset + 1
        y, x = divmod(offset, source.width)
        y -= h // 2
        box = (x, y, x + w, y + h)
        if (
            x + w <= source.width
            and 0 <= y <= source.height - h
            and source.crop(box) == patch
        ):
            return box
    return None


def screen(
    records,
    use_sift=False,
    *,
    cache_dir=None,
    copy_move=None,
    photo_filter=True,
    workers=None,
):
    found = {}
    exact_whole_pairs = set()

    def add(i, j, method, score, left, right, transform, **extra):
        a = records[i]
        b = records[j]
        key = [(r["paper"], r["file"], r["sha256"]) for r in (a, b)]
        uid = digest(json.dumps([key, method, left, right, transform]).encode())[:24]
        if uid in found:
            return
        found[uid] = dict(
            id=uid,
            a=a,
            b=b,
            method=method,
            score=score,
            box_a=left,
            box_b=right,
            transform=transform,
            **extra,
        )

    if use_sift:
        from geometry import (
            FeatureCache,
            compare_cached,
            detect_copy_move,
            shortlist_faiss,
        )

        # Fast whole-image exact SHA-256 + dHash screening (no slow 32x32 tile or O(N^2) locate loops).
        whole_hash = defaultdict(list)
        whole_thumbs = []
        dhash_pairs = set()

        for j, b in enumerate(records):
            with Image.open(b["file"]) as source:
                image = source.convert("L")
            full = (0, 0, *image.size)
            for name, view in variants(image):
                key = (view.size, digest(view.tobytes()))
                for i in whole_hash.get(key, ()):
                    pair = (i, j) if i < j else (j, i)
                    if pair not in exact_whole_pairs:
                        exact_whole_pairs.add(pair)
                        add(i, j, "gray-sha256", 1.0, full, full, name)
            whole_hash[image.size, digest(image.tobytes())].append(j)

            thumb = image.resize((96, 96))
            for name, view in variants(thumb):
                sig = signature(view)
                for i, (old, old_sig, size) in enumerate(whole_thumbs):
                    pair = (i, j)
                    if pair in exact_whole_pairs or pair in dhash_pairs:
                        continue
                    if (sig ^ old_sig).bit_count() > 6:
                        continue
                    if abs(size[0] * image.height / (size[1] * image.width) - 1) > 0.03:
                        continue
                    err = ImageStat.Stat(ImageChops.difference(old, view)).rms[0]
                    if err < 5 and ImageStat.Stat(view).stddev[0] > 12:
                        dhash_pairs.add(pair)
                        add(i, j, "dhash-rms", 1 - err / 255, (0, 0, *size), full, name)
            whole_thumbs.append((thumb, signature(thumb), image.size))

        # Disk-cached parallel 4-variant RootSIFT extraction.
        cache = FeatureCache(cache_dir=cache_dir, workers=workers)
        feats, feat_stats = cache.get_many(records, photo_filter=photo_filter)

        if use_sift == "indexed":
            candidates, df_stats = shortlist_faiss(records, feats)
        else:
            photo_idxs = [i for i, f in enumerate(feats) if f.get("has_features")]
            candidates = {
                (photo_idxs[a_pos], photo_idxs[b_pos])
                for a_pos in range(len(photo_idxs))
                for b_pos in range(a_pos + 1, len(photo_idxs))
            }
            df_stats = {}

        max_crowd = max(5, int(0.05 * max(1, feat_stats["photo_passed"])))
        for i, j in sorted(candidates):
            if (i, j) in exact_whole_pairs:
                continue
            regions_found = compare_cached(
                feats[i],
                feats[j],
                df_a=df_stats.get(i),
                max_crowd=max_crowd if df_stats else None,
            )
            for reg in regions_found:
                add(i, j, **reg)

        do_copy_move = True if copy_move is None else bool(copy_move)
        if do_copy_move:
            for i, feat in enumerate(feats):
                if not feat.get("has_features"):
                    continue
                for reg in detect_copy_move(feat):
                    add(i, i, **reg)

        return list(found.values())

    # Legacy exact-tile + locate path (when neither --sift nor --indexed is requested).
    index = defaultdict(list)
    whole = []
    seen_pairs = set()

    def add_legacy(i, j, method, score, left, right, transform, **extra):
        if (i, j) in seen_pairs:
            return
        seen_pairs.add((i, j))
        add(i, j, method, score, left, right, transform, **extra)

    for j, b in enumerate(records):
        with Image.open(b["file"]) as source:
            image = source.convert("L")
        full = (0, 0, *image.size)

        for box in regions(image):
            patch = image.crop(box)
            if box != full and ImageStat.Stat(patch).stddev[0] < 12:
                continue
            for name, view in variants(patch):
                key = (box == full, view.size, digest(view.tobytes()))
                hits = index.get(key, ())
                if len(hits) > 40 and box != full:
                    continue
                for i, other in hits:
                    add_legacy(
                        i,
                        j,
                        "gray-sha256" if box == full else "tile",
                        1.0,
                        other,
                        box,
                        name,
                    )
            index[box == full, patch.size, digest(patch.tobytes())].append((j, box))
        thumb = image.resize((96, 96))
        for name, view in variants(thumb):
            sig = signature(view)
            for i, (old, old_sig, size) in enumerate(whole):
                if (i, j) in seen_pairs or (sig ^ old_sig).bit_count() > 6:
                    continue
                if abs(size[0] * image.height / (size[1] * image.width) - 1) > 0.03:
                    continue
                err = ImageStat.Stat(ImageChops.difference(old, view)).rms[0]
                if err < 5 and ImageStat.Stat(view).stddev[0] > 12:
                    add_legacy(
                        i, j, "dhash-rms", 1 - err / 255, (0, 0, *size), full, name
                    )
        for i, (_, _, size) in enumerate(whole):
            if (i, j) in seen_pairs or size == image.size:
                continue
            if not (
                all(x <= y for x, y in zip(size, image.size))
                or all(x >= y for x, y in zip(size, image.size))
            ):
                continue
            with Image.open(records[i]["file"]) as source:
                old_image = source.convert("L")
            box = locate(old_image, image)
            if box:
                add_legacy(i, j, "exact-crop", 1.0, box, full, "identity")
            else:
                box = locate(image, old_image)
                if box:
                    add_legacy(i, j, "exact-crop", 1.0, (0, 0, *size), box, "identity")
        whole.append((thumb, signature(thumb), image.size))
    return list(found.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--review", nargs=3, metavar=("ID", "STATUS", "NOTE"))
    parser.add_argument("--sift", action="store_true")
    parser.add_argument("--indexed", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--copy-move",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run within-figure copy-move detection (default: enabled with --sift/--indexed)",
    )
    parser.add_argument(
        "--no-photo-filter",
        action="store_true",
        help="Disable photo-texture filter and extract RootSIFT on all images",
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    import sys

    from trail import snapshot

    details = {"argv": sys.argv, "cwd": str(Path.cwd())}
    snapshot(
        args.manifest, out, "review-start" if args.review else "screen-start", details
    )
    db = sqlite3.connect(out / "audit.db")
    db.execute(
        "CREATE TABLE IF NOT EXISTS reviews(id TEXT,status TEXT,note TEXT,at TEXT)"
    )
    if args.review:
        uid, status, note = args.review
        if (
            status
            not in ("pending", "explained", "artifact", "unresolved", "confirmed")
            or not note.strip()
        ):
            parser.error("Invalid review status or empty note")
        rows = json.loads((out / "matches.json").read_text())
        if uid not in {row["id"] for row in rows}:
            parser.error("Unknown match")
        db.execute(
            "INSERT INTO reviews VALUES(?,?,?,?)",
            (uid, status, note, datetime.now(UTC).isoformat()),
        )
        db.commit()
    else:
        records, errors = [], []
        for entry in json.loads(args.manifest.read_text()):
            try:
                path = (args.manifest.parent / entry["file"]).resolve()
                path.relative_to(args.manifest.parent.resolve())
                with Image.open(path) as im:
                    im.load()
                records.append(
                    dict({"caption": "", "modality": "unknown", "url": ""}, **entry)
                    | {
                        "file": str(path),
                        "sha256": digest(path.read_bytes()),
                        "paper": str(entry["paper"]),
                    }
                )
            except (OSError, ValueError, KeyError, Image.DecompressionBombError) as exc:
                errors.append(str(exc))
        (out / "coverage.json").write_text(
            json.dumps({"images": len(records), "errors": errors}, indent=2)
        )
        use_sift = "indexed" if args.indexed else args.sift
        cache_dir = args.cache_dir if args.cache_dir is not None else out / ".feature_cache"
        rows = screen(
            records,
            use_sift,
            cache_dir=cache_dir,
            copy_move=args.copy_move,
            photo_filter=not args.no_photo_filter,
            workers=args.workers,
        )
    for row in rows:
        history = db.execute(
            "SELECT status,note,at FROM reviews WHERE id=? ORDER BY rowid", (row["id"],)
        ).fetchall()
        row["status"] = history[-1][0] if history else "pending"
        row["notes"] = [f"{at} {status}: {note}" for status, note, at in history]
    from report import export

    db.close()
    export(rows, out)
    print(
        "Evidence SHA-256",
        snapshot(
            args.manifest,
            out,
            "review-complete" if args.review else "screen-complete",
            details,
        ),
    )
    print(f"{len(rows)} candidates in {out}")


if __name__ == "__main__":
    main()
