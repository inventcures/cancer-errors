"""NCBI search and PMC AWS acquisition."""

import argparse
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from acquire import FORMATS, modality, save

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"

COMMERCIAL_LICENSES = frozenset({"CC BY", "CC0", "CC BY-SA"})
ALL_OA_CC_LICENSES = frozenset(
    {
        "CC BY",
        "CC0",
        "CC BY-SA",
        "CC BY-NC",
        "CC BY-NC-SA",
        "CC BY-NC-ND",
        "CC BY-ND",
    }
)

PRESERVED_META_KEYS = (
    "openalex_id",
    "cited_by_count",
    "crossref_cited_by_count",
    "publication_year",
    "journal",
    "pi_clusters",
    "cancer_types",
    "pediatric_class",
    "has_experimental_imaging_likely",
    "has_retraction",
    "has_correction",
    "has_expression_of_concern",
    "correction_mentions_figure",
    "pubpeer_url",
    "pubpeer_comments",
    "pubpeer_status",
    "priority_score",
)


def normalize_pmcid(value):
    text = str(value).strip()
    if "/" in text:
        text = text.rstrip("/").rsplit("/", 1)[-1]
    match = re.fullmatch(r"(?:PMC)?(\d+)(?:\.\d+)?", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"Invalid PMCID: {value!r}")
    return int(match.group(1))


def media_path(url, version):
    u = urlsplit(url)
    parts = u.path.split("/")
    if (
        u.netloc != "pmc-oa-opendata"
        or len(parts) != 3
        or parts[1] != version
        or parts[2] in ("", ".", "..")
    ):
        raise ValueError("Unexpected media path")
    return u.path[1:]


RECEIPTS = None
_RECEIPT_LOCK = threading.Lock()


def receipt(url, attempt, **fields):
    if RECEIPTS is None:
        return
    from datetime import UTC, datetime

    line = (
        json.dumps(
            {
                "utc": datetime.now(UTC).isoformat(),
                "url": url,
                "attempt": attempt + 1,
                **fields,
            }
        )
        + "\n"
    )
    with _RECEIPT_LOCK, RECEIPTS.open("a") as stream:
        stream.write(line)


def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as r:
                data = r.read(64 * 1024**2 + 1)
            if len(data) > 64 * 1024**2:
                raise ValueError("oversized object")
            receipt(
                url,
                attempt,
                status=r.status,
                final_url=r.url,
                etag=r.headers.get("ETag"),
                date=r.headers.get("Date"),
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
            return data
        except OSError as error:
            receipt(url, attempt, error=str(error))
            if attempt == 2 or getattr(error, "code", 0) in (403, 404):
                raise
            time.sleep(2**attempt)


def _attach_extra_meta(target, extra_meta):
    if not extra_meta:
        return target
    for key in PRESERVED_META_KEYS:
        if key in extra_meta and extra_meta[key] is not None:
            target[key] = extra_meta[key]
    return target


def _verify_cached_rows(folder, rows):
    if not rows:
        return False
    for row in rows:
        rel = row.get("file")
        if not rel:
            return False
        path = folder / rel
        if not path.is_file():
            return False
        source = row.get("source") or ""
        md5_vals = parse_qs(urlsplit(source).query).get("md5")
        if md5_vals:
            if hashlib.md5(path.read_bytes()).hexdigest() != md5_vals[0]:
                return False
        elif path.stat().st_size == 0:
            return False
    return True


def collect(
    folder,
    uid,
    allow_nc=False,
    extra_meta=None,
    cached_paper=None,
    cached_rows=None,
):
    num_id = normalize_pmcid(uid)
    allowed_licenses = ALL_OA_CC_LICENSES if allow_nc else COMMERCIAL_LICENSES

    if (
        cached_paper
        and cached_paper.get("status") == "downloaded"
        and cached_paper.get("license_code") in allowed_licenses
        and _verify_cached_rows(folder, cached_rows)
    ):
        paper = _attach_extra_meta(dict(cached_paper), extra_meta)
        rows = [_attach_extra_meta(dict(row), extra_meta) for row in cached_rows]
        return paper, rows

    version = f"PMC{num_id}.1"
    paper = {"version_id": version, "errors": []}
    rows = []

    def asset(url):
        key = media_path(url, version)
        path = folder / key
        path.parent.mkdir(exist_ok=True, parents=True)
        expected = parse_qs(urlsplit(url).query)["md5"][0]
        if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != expected:
            data = fetch(BASE + key)
            if hashlib.md5(data).hexdigest() != expected:
                raise ValueError("checksum mismatch")
            save(path, data)
        return path

    try:
        try:
            meta = json.loads(fetch(BASE + version + "/" + version + ".json"))
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            prefix = f"PMC{num_id}."
            listing = ET.fromstring(
                fetch(BASE + "?list-type=2&delimiter=%2F&prefix=" + prefix)
            )
            versions = [
                int(node.text.removeprefix(prefix).rstrip("/"))
                for node in listing.findall("{*}CommonPrefixes/{*}Prefix")
            ]
            if not versions:
                raise
            version = prefix + str(max(versions))
            paper["version_id"] = version
            meta = json.loads(fetch(BASE + version + "/" + version + ".json"))
        paper.update(meta)
        _attach_extra_meta(paper, extra_meta)
        if (
            not meta.get("is_pmc_openaccess")
            or meta.get("license_code") not in allowed_licenses
        ):
            paper["status"] = "excluded license"
            return paper, rows
        root = ET.parse(asset(meta["xml_url"]))
        captions = {}
        for fig in root.findall(".//{*}fig"):
            caption = " ".join("".join(c.itertext()) for c in fig.findall("{*}caption"))
            for g in fig.findall(".//{*}graphic"):
                href = g.get("{http://www.w3.org/1999/xlink}href", "")
                captions[Path(href).stem] = caption
        for url in meta.get("media_urls") or []:
            if Path(urlsplit(url).path).suffix.lower() not in FORMATS | {".webp"}:
                continue
            try:
                path = asset(url)
                caption = captions.get(path.stem, "")
                row = {
                    "file": str(path.relative_to(folder)),
                    "paper": meta["pmcid"],
                    "caption": caption,
                    "modality": modality(caption),
                    "url": "https://pmc.ncbi.nlm.nih.gov/articles/"
                    + meta["pmcid"]
                    + "/",
                    "source": url,
                    "title": meta["title"],
                    "doi": meta.get("doi"),
                    "license": meta["license_code"],
                    "retracted": meta.get("is_retracted"),
                }
                _attach_extra_meta(row, extra_meta)
                rows.append(row)
            except (OSError, ValueError, KeyError) as exc:
                paper["errors"].append([url, str(exc)])
        paper["status"] = (
            "partial" if paper["errors"] else ("downloaded" if rows else "no images")
        )
    except (OSError, ValueError, KeyError, ET.ParseError) as exc:
        _attach_extra_meta(paper, extra_meta)
        paper.update(status="error", error=str(exc))
    return paper, rows


def load_pmcids_file(path):
    """Load PMCIDs (and optional OpenAlex/enrich metadata) from JSON or text file."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    entries = []
    if path.suffix.lower() == ".json" or raw[0] in "[{":
        payload = json.loads(raw)
        if isinstance(payload, dict):
            for key in ("papers", "cohort", "works", "results", "items"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
            else:
                raise ValueError("JSON dict does not contain a papers list")
        if not isinstance(payload, list):
            raise ValueError("Expected JSON list of PMCIDs or paper dicts")
        for item in payload:
            if isinstance(item, dict):
                pmcid = item.get("pmcid") or item.get("id")
                if not pmcid:
                    continue
                entries.append((normalize_pmcid(pmcid), item))
            else:
                entries.append((normalize_pmcid(item), None))
    else:
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            entries.append((normalize_pmcid(line), None))

    seen = set()
    deduped = []
    for num_id, meta in entries:
        if num_id in seen:
            continue
        seen.add(num_id)
        deduped.append((num_id, meta))
    return deduped


def esearch_pmc(term, retmax=100):
    """Paginated NCBI E-utilities esearch for PMC IDs."""
    ids = []
    total_count = None
    retstart = 0
    while len(ids) < retmax:
        batch = min(1000, retmax - len(ids))
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urlencode(
            {
                "db": "pmc",
                "term": term,
                "retmax": batch,
                "retstart": retstart,
                "retmode": "json",
            }
        )
        result = json.loads(fetch(url))["esearchresult"]
        if total_count is None:
            total_count = int(result.get("count", 0))
        batch_ids = result.get("idlist") or []
        if not batch_ids:
            break
        ids.extend(batch_ids)
        retstart += len(batch_ids)
        if retstart >= total_count:
            break
    return {"count": str(total_count or 0), "idlist": ids[:retmax]}


def _load_existing_cache(folder):
    cached_papers = {}
    cached_rows = {}
    papers_path = folder / "papers.json"
    manifest_path = folder / "manifest.json"
    if papers_path.exists():
        try:
            for item in json.loads(papers_path.read_text(encoding="utf-8")):
                pid = item.get("pmcid") or item.get("version_id")
                if pid:
                    try:
                        cached_papers[normalize_pmcid(pid)] = item
                    except ValueError:
                        pass
        except (OSError, ValueError):
            pass
    if manifest_path.exists():
        try:
            for row in json.loads(manifest_path.read_text(encoding="utf-8")):
                pid = row.get("paper")
                if pid:
                    try:
                        cached_rows.setdefault(normalize_pmcid(pid), []).append(row)
                    except ValueError:
                        pass
        except (OSError, ValueError):
            pass
    return cached_papers, cached_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--term", default="neuroblastoma[Title]")
    p.add_argument(
        "--pmcids-file",
        type=Path,
        default=None,
        help="Path to JSON cohort manifest (from discover.py/enrich.py) or plain-text PMCID list",
    )
    p.add_argument(
        "--commercial-only",
        action="store_true",
        help="Restrict to commercial-friendly licenses (CC BY, CC0, CC BY-SA)",
    )
    p.add_argument(
        "--retmax",
        type=int,
        default=100,
        help="Maximum number of PMC IDs to retrieve from NCBI esearch (default: 100)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Concurrent download workers (default: 12)",
    )
    args = p.parse_args(argv)
    if args.retmax < 1:
        p.error("--retmax must be positive")
    if args.workers < 1:
        p.error("--workers must be positive")

    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    global RECEIPTS
    RECEIPTS = folder / "requests.jsonl"

    if args.pmcids_file is not None:
        targets = load_pmcids_file(args.pmcids_file)
        if not targets:
            raise ValueError("empty pmcids file")
    else:
        snapshot = folder / "search.json"
        term = f"({args.term}) AND open access[filter] AND 2016/12/16:2026/12/16[dp] AND hasabstract[filter]"
        if not snapshot.exists():
            result = esearch_pmc(term, retmax=args.retmax)
            if not result["idlist"]:
                raise ValueError("empty search")
            save(snapshot, json.dumps({"term": term, "result": result}).encode())
        search = json.loads(snapshot.read_text())
        if term != search["term"]:
            p.error("Use a separate directory for a new search")
        targets = [(normalize_pmcid(uid), None) for uid in search["result"]["idlist"]]

    allow_nc = not args.commercial_only
    cached_papers, cached_rows = _load_existing_cache(folder)

    papers, rows = [], []
    flush_every = 1 if len(targets) <= 50 else 25

    def _run_one(item):
        num_id, extra_meta = item
        return collect(
            folder,
            num_id,
            allow_nc=allow_nc,
            extra_meta=extra_meta,
            cached_paper=cached_papers.get(num_id),
            cached_rows=cached_rows.get(num_id),
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, (paper, images) in enumerate(pool.map(_run_one, targets), start=1):
            papers.append(paper)
            rows.extend(images)
            if idx % flush_every == 0 or idx == len(targets):
                for name, data in [("papers", papers), ("manifest", rows)]:
                    save(
                        folder / (name + ".json"),
                        json.dumps(data, indent=2).encode(),
                    )
    print(len(papers), "records", len(rows), "images")


if __name__ == "__main__":
    main()
