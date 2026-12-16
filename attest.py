"""Re-fetch public metadata and compare retained files with source MD5 values."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pmc
from trail import record


def verify_paper(paper):
    version = paper["version_id"]
    url = pmc.BASE + version + "/" + version + ".json"
    raw = pmc.fetch(url)
    target = out / (version + ".json")
    target.write_bytes(raw)
    metadata = json.loads(raw)
    changes = [k for k, v in metadata.items() if paper.get(k) != v]
    checks = []
    for source in [metadata.get("xml_url"), *(metadata.get("media_urls") or [])]:
        if not source:
            continue
        path = folder / pmc.media_path(source, version)
        if path.is_file():
            expected = pmc.parse_qs(pmc.urlsplit(source).query)["md5"][0]
            data = path.read_bytes()
            checks.append(
                {
                    "source": source,
                    "path": str(path),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "verified": hashlib.md5(data).hexdigest() == expected,
                }
            )
    return {"url": url, "metadata_differences": changes, "files": checks}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    pmc.RECEIPTS = out / "requests.jsonl"
    with ThreadPoolExecutor(10) as pool:
        results = list(
            pool.map(verify_paper, json.loads((folder / "papers.json").read_text()))
        )
    (out / "checks.json").write_text(json.dumps(results, indent=2))
    checks = {f["path"]: f for item in results for f in item["files"]}
    missing = [
        r["file"]
        for r in json.loads((folder / "manifest.json").read_text())
        if str(folder / r["file"]) not in checks
    ]
    print(len(checks), "assets", len(missing), "missing")
    print(
        record(
            out / "trail",
            "metadata-recheck",
            [
                *out.glob("*.*"),
                Path(__file__),
                Path(pmc.__file__),
                folder / "papers.json",
                folder / "manifest.json",
                *(Path(k) for k in checks),
            ],
            {"missing": missing},
        )
    )
    if (
        missing
        or not all(f["verified"] for f in checks.values())
        or any(r["metadata_differences"] for r in results)
    ):
        raise SystemExit("Review discrepancies in checks.json")
