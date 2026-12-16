"""Collect Europe PMC search metadata and licensed image files for a local audit."""

import argparse
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
CANCER = "(cancer OR neoplasm* OR tumor* OR tumour* OR leukemia OR leukaemia OR lymphoma OR sarcoma OR carcinoma OR glioma)"
PED = (
    """(neuroblastoma OR medulloblastoma OR DIPG OR "diffuse midline glioma"
OR osteosarcoma OR "Ewing sarcoma" OR rhabdomyosarcoma OR "Wilms tumor"
OR retinoblastoma OR ((child* OR pediatric OR paediatric OR adolescent*) AND """
    + CANCER
    + "))"
)
FORMATS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".bmp"}


def download(url):
    time.sleep(0.35)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(128 * 1024**2 + 1)
    if len(data) > 128 * 1024**2:
        raise ValueError("download exceeds 128 MiB")
    return data


def search(query, limit, get):
    seen = set()
    cursor = "*"
    count = 0
    while count < limit:
        params = urllib.parse.urlencode(
            {
                "query": query,
                "format": "json",
                "resultType": "core",
                "cursorMark": cursor,
                "pageSize": min(100, limit - count),
            }
        )
        page = json.loads(get(BASE + "search?" + params))
        records = page["resultList"]["result"]
        for record in records:
            keys = {
                (k, str(record[k]).lower())
                for k in ("doi", "pmid", "pmcid")
                if record.get(k)
            }
            if keys and seen.intersection(keys):
                seen.update(keys)
                continue
            seen.update(keys)
            yield record
            count += 1
        nxt = page.get("nextCursorMark")
        if not records or not nxt or nxt == cursor:
            break
        cursor = nxt


MODALITY_PATTERNS = (
    (
        "western_blot",
        re.compile(
            r"\b(?:western\s+blots?|immunoblots?|immunoblotting|blots?|blotting|"
            r"northern\s+blots?|southern\s+blots?|dot\s+blots?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "flow_cytometry",
        re.compile(
            r"\b(?:flow\s+cytometr(?:y|ic)|facs|cytometr(?:y|ic)|"
            r"gating\s+strateg(?:y|ies)|annexin\s+v)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "microscopy_ihc",
        re.compile(
            r"\b(?:microscop(?:y|ic|e)|immunofluorescen(?:ce|t)|"
            r"immunohistochem(?:istry|ical)|ihc|h\s*&\s*e|hematoxylin|"
            r"confocal|histolog(?:y|ical)|patholog(?:y|ical)|tunel|"
            r"ki-?67|dapi|transwell|wound\s+healing|colony\s+formation|"
            r"scratch\s+assay|bioluminescen(?:ce|t)|brightfield|"
            r"phase[- ]contrast|staining|stained)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "xenograft_photo",
        re.compile(
            r"\b(?:xenografts?|nude\s+mi(?:ce|ouse)|subcutaneous\s+tumou?rs?|"
            r"excised\s+tumou?rs?|tumou?r\s+photographs?|"
            r"tumou?r[- ]bearing\s+mi(?:ce|ouse)|gross\s+morphology|"
            r"macroscopic\s+(?:view|images?|photographs?)|orthotopic\s+tumou?rs?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "gel",
        re.compile(
            r"\b(?:gels?|agarose|sds-?page|electrophoresis|rt-?pcr\s+gel|"
            r"zymograph(?:y|ic)|coomassie)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "plot_schematic",
        re.compile(
            r"\b(?:graphs?|plots?|bar\s+charts?|box\s+plots?|scatter\s+plots?|"
            r"kaplan-?meier|survival\s+curves?|heatmaps?|volcano\s+plots?|"
            r"schematics?|diagrams?|workflows?|flowcharts?|histograms?|"
            r"roc\s+curves?|forest\s+plots?|violin\s+plots?|dot\s+plots?)\b",
            re.IGNORECASE,
        ),
    ),
)


def modality(caption):
    text = caption or ""
    for label, pattern in MODALITY_PATTERNS:
        if pattern.search(text):
            return label
    return "unknown"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def collect(article, folder, get):
    pmc = article["pmcid"]
    base = BASE + pmc + "/"
    xml = ET.fromstring(get(base + "fullTextXML"))
    captions = {}
    for fig in xml.findall(".//{*}fig"):
        caption = " ".join("".join(c.itertext()) for c in fig.findall("{*}caption"))
        for graphic in fig.findall(".//{*}graphic"):
            href = graphic.get(
                "{http://www.w3.org/1999/xlink}href", graphic.get("href", "")
            )
            captions[Path(href).stem] = caption
    url = base + "supplementaryFiles"
    rows = []
    with zipfile.ZipFile(io.BytesIO(get(url))) as archive:
        if sum(m.file_size for m in archive.infolist()) > 512 * 1024**2:
            raise ValueError("archive exceeds 512 MiB")
        for index, member in enumerate(archive.infolist()):
            src = Path(member.filename)
            suffix = src.suffix.lower()
            if suffix not in FORMATS or member.is_dir():
                continue
            data = archive.read(member)
            digest = hashlib.sha256(data).hexdigest()
            filename = f"{pmc}-{index}-{digest[:12]}{suffix}"
            save(folder / filename, data)
            caption = captions.get(src.stem, "")
            rows.append(
                {
                    "file": filename,
                    "paper": pmc,
                    "caption": caption,
                    "modality": modality(caption),
                    "url": f"https://europepmc.org/articles/{pmc}",
                    "source": url,
                    "member": member.filename,
                    "sha256": digest,
                    "license": article["license"],
                    "doi": article.get("doi"),
                    "title": article.get("title"),
                }
            )
    return rows


def main(argv=None, get=download):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--scope", choices=["pediatric", "all"], default="pediatric")
    parser.add_argument("--query", help="Override the disease expression")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("limit must be positive")
    out = args.folder
    out.mkdir(exist_ok=True, parents=True)
    manifest = out / "manifest.json"
    cached = {}
    if manifest.exists():
        for row in json.loads(manifest.read_text()):
            cached.setdefault(row["paper"], []).append(row)
    disease = args.query or (
        PED if args.scope == "pediatric" else CANCER + " OR " + PED
    )
    query = f"({disease}) AND FIRST_PDATE:[2016-12-16 TO 2026-12-16]"
    papers, figures = [], []
    for article in search(query, args.limit, get):
        pmc = article.get("pmcid") or ""
        entry = {"metadata": article, "query": query, "status": "unavailable"}
        papers.append(entry)
        license_name = (article.get("license") or "").lower().replace("-", " ")
        if (
            re.fullmatch("PMC[0-9]+", pmc)
            and article.get("isOpenAccess") == "Y"
            and license_name in {"cc by", "cc by sa", "cc0"}
        ):
            try:
                rows = cached.get(pmc, [])
                if not rows or not all(
                    Path(r["file"]).name == r["file"]
                    and (out / r["file"]).is_file()
                    and hashlib.sha256((out / r["file"]).read_bytes()).hexdigest()
                    == r["sha256"]
                    for r in rows
                ):
                    rows = collect(article, out, get)
                figures.extend(rows)
                entry.update(
                    status="downloaded" if rows else "no_images", images=len(rows)
                )
            except (
                OSError,
                ET.ParseError,
                ValueError,
                zipfile.BadZipFile,
                RuntimeError,
            ) as exc:
                entry.update(status="error", error=str(exc))
        save(manifest, json.dumps(figures, indent=2).encode())
        save(out / "papers.json", json.dumps(papers, indent=2).encode())
    print(f"{len(papers)} papers, {len(figures)} images")
    if not papers:
        raise SystemExit("No papers returned. Existing outputs unchanged.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Acquisition failed: {error}") from error
