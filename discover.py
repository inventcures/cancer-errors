"""Tier 1 Pediatric Oncology PI & Paper discovery via OpenAlex."""

import argparse
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from acquire import save

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
USER_AGENT = "cancer-errors-audit/1.0 (mailto:acgt0101@gmail.com)"
YEAR_RANGE = "2016-2026"
SELECT_FIELDS = (
    "id,doi,ids,title,publication_year,cited_by_count,open_access,"
    "primary_location,authorships,abstract_inverted_index,concepts,topics,mesh,type"
)

PEDIATRIC_CANCERS = {
    "neuroblastoma": ("neuroblastoma",),
    "pediatric_all": (
        "pediatric acute lymphoblastic leukemia",
        "childhood acute lymphoblastic leukemia",
        "childhood ALL",
    ),
    "pediatric_aml": (
        "pediatric acute myeloid leukemia",
        "childhood acute myeloid leukemia",
        "childhood AML",
    ),
    "dipg_dmg": (
        "diffuse intrinsic pontine glioma",
        "diffuse midline glioma",
        "DIPG",
    ),
    "medulloblastoma": ("medulloblastoma",),
    "osteosarcoma": ("osteosarcoma",),
    "ewing_sarcoma": ("Ewing sarcoma",),
    "rhabdomyosarcoma": ("rhabdomyosarcoma",),
    "wilms_tumor": ("Wilms tumor", "nephroblastoma"),
    "retinoblastoma": ("retinoblastoma",),
    "ependymoma_hepatoblastoma": ("ependymoma", "hepatoblastoma"),
}

# Pre-compiled patterns for cancer detection in text (title + abstract + concepts)
CANCER_TEXT_PATTERNS = {
    slug: re.compile(
        r"\b(?:" + "|".join(re.escape(term) for term in terms) + r")\b",
        re.IGNORECASE,
    )
    for slug, terms in PEDIATRIC_CANCERS.items()
}

# Inherently pediatric tumors (overwhelmingly pediatric even if "child" is omitted)
INHERENTLY_PEDIATRIC_RE = re.compile(
    r"\b(?:neuroblastoma|medulloblastoma|diffuse\s+intrinsic\s+pontine\s+glioma|"
    r"diffuse\s+midline\s+glioma|dipg|wilms\s+tumou?r|nephroblastoma|"
    r"retinoblastoma|hepatoblastoma|rhabdomyosarcoma|ewing\s+sarcoma|"
    r"pediatric\s+acute\s+(?:lymphoblastic|myeloid)\s+leuk(?:a)?emia|"
    r"childhood\s+acute\s+(?:lymphoblastic|myeloid)\s+leuk(?:a)?emia)\b",
    re.IGNORECASE,
)

PEDIATRIC_AGE_RE = re.compile(
    r"\b(?:p(?:a)?ediatric|child(?:ren|hood)?|infant(?:s|ile)?|neonat(?:e|al|es)|"
    r"adolescent(?:s|ce)?|juvenile|young\s+patients?|boys?\s+and\s+girls?|"
    r"children'?s\s+oncology\s+group|st\.?\s*jude)\b",
    re.IGNORECASE,
)

ADULT_AGE_RE = re.compile(
    r"\b(?:adult(?:s)?|elderly|geriatric|postmenopausal|older\s+patients?|"
    r"prostate\s+cancer|colorectal\s+cancer|non-small\s+cell\s+lung\s+cancer|"
    r"nsclc|pancreatic\s+ductal|hepatocellular\s+carcinoma|ovarian\s+cancer|"
    r"breast\s+cancer)\b",
    re.IGNORECASE,
)

PRECLINICAL_RE = re.compile(
    r"\b(?:xenograft(?:s)?|pdx|patient-derived\s+xenograft|nude\s+mi(?:ce|ouse)|"
    r"murine|mi(?:ce|ouse)\s+model|in\s+vitro|in\s+vivo|cell\s+line(?:s)?|"
    r"western\s+blot(?:s|ting)?|immunoblot(?:s|ting)?|immunohistochem(?:istry|ical)|"
    r"immunofluorescen(?:ce|t)|flow\s+cytometr(?:y|ic)|facs|knockdown|knockout|"
    r"crispr|shrna|sirna|plasmid|transfection|organoid(?:s)?|orthotopic|"
    r"subcutaneous\s+tumou?r|apoptosis|proliferation|migration|invasion|"
    r"transwell|colony\s+formation|scratch\s+assay|wound\s+healing|"
    r"tumou?r\s+growth|microscop(?:y|ic)|confocal|histolog(?:y|ical)|"
    r"tunel|ki-?67|gel\s+electrophoresis|sds-page|sh-sy5y|sk-n-be|kelly|imr-32|"
    r"mg-63|u2os|saos-2|daoy|d283)\b",
    re.IGNORECASE,
)

CLINICAL_RE = re.compile(
    r"\b(?:clinical\s+trial|phase\s+(?:i|ii|iii|1|2|3)|randomi[sz]ed|"
    r"retrospective\s+(?:cohort|study|analysis)|prospective\s+(?:cohort|study)|"
    r"overall\s+survival|event-free\s+survival|progression-free\s+survival|"
    r"chemotherapy\s+regimen|patient\s+outcomes?|case\s+report|case\s+series|"
    r"multicenter|multi-center|registry|seer|meta-analysis|systematic\s+review|"
    r"hospitali[sz]ed|surgical\s+resection|radiotherapy|prognostic\s+factors?|"
    r"clinical\s+characteristics|patients?\s+enrolled|median\s+age|"
    r"follow-up\s+period)\b",
    re.IGNORECASE,
)

EXPERIMENTAL_IMAGING_RE = re.compile(
    r"\b(?:western\s+blot(?:s|ting)?|immunoblot(?:s|ting)?|microscop(?:y|ic)|"
    r"immunofluorescen(?:ce|t)|immunohistochem(?:istry|ical)|ihc|h\s*&\s*e|"
    r"histolog(?:y|ical)|confocal|xenograft(?:s)?|nude\s+mi(?:ce|ouse)|pdx|"
    r"flow\s+cytometr(?:y|ic)|facs|transwell|wound\s+healing|colony\s+formation|"
    r"gel\s+electrophoresis|sds-page|agarose|tunel|ki-?67|dapi|"
    r"subcutaneous\s+tumou?r|excised\s+tumou?r|bioluminescen(?:ce|t)|"
    r"in\s+vitro|in\s+vivo|cell\s+line(?:s)?|staining)\b",
    re.IGNORECASE,
)

PEDIATRIC_MESH_TERMS = frozenset(
    {"child", "child, preschool", "infant", "infant, newborn", "adolescent", "pediatrics"}
)
ADULT_MESH_TERMS = frozenset(
    {"adult", "aged", "aged, 80 and over", "middle aged", "young adult"}
)


class OpenAlexClient:
    """Polite OpenAlex HTTP client with rate limiting and exponential backoff."""

    def __init__(
        self,
        user_agent=USER_AGENT,
        min_interval=0.12,
        max_retries=4,
        timeout=25,
        opener=None,
        sleep_fn=time.sleep,
    ):
        self.user_agent = user_agent
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._opener = opener
        self._sleep = sleep_fn
        self._last_request = 0.0

    def get_json(self, url):
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_request
            if self.min_interval > 0 and elapsed < self.min_interval:
                self._sleep(self.min_interval - elapsed)
            self._last_request = time.monotonic()

            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "application/json",
                },
            )
            try:
                if self._opener is not None:
                    data = self._opener(req)
                    if isinstance(data, (bytes, bytearray)):
                        return json.loads(data.decode("utf-8"))
                    if isinstance(data, str):
                        return json.loads(data)
                    return data
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    retry_after = None
                    if exc.headers:
                        ra = exc.headers.get("Retry-After")
                        if ra and str(ra).isdigit():
                            retry_after = float(ra)
                    delay = retry_after if retry_after is not None else (2**attempt)
                    self._sleep(delay)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < self.max_retries - 1:
                    self._sleep(2**attempt)
                    continue
                raise

    def iter_works(self, filter_expr, max_results, sort="cited_by_count:desc", per_page=200):
        """Yield up to max_results OpenAlex work dicts using cursor pagination."""
        cursor = "*"
        yielded = 0
        while yielded < max_results and cursor:
            page_size = min(per_page, max_results - yielded)
            params = urllib.parse.urlencode(
                {
                    "filter": filter_expr,
                    "sort": sort,
                    "per-page": page_size,
                    "cursor": cursor,
                    "select": SELECT_FIELDS,
                }
            )
            payload = self.get_json(f"{OPENALEX_WORKS_URL}?{params}")
            results = payload.get("results") or []
            if not results:
                break
            for work in results:
                yield work
                yielded += 1
                if yielded >= max_results:
                    break
            next_cursor = (payload.get("meta") or {}).get("next_cursor")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor


def extract_pmcid(raw):
    """Normalize an OpenAlex PMCID string or URL to 'PMC<digits>' or None."""
    if not raw:
        return None
    text = str(raw).strip().rstrip("/")
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    match = re.fullmatch(r"(?:PMC)?(\d+)", text, re.IGNORECASE)
    if not match:
        return None
    return f"PMC{match.group(1)}"


def normalize_doi(raw):
    if not raw:
        return None
    text = str(raw).strip()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    return text or None


def reconstruct_abstract(inverted_index):
    """Reconstruct plain abstract text from OpenAlex abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pairs = []
    for word, positions in inverted_index.items():
        if not positions:
            continue
        for pos in positions:
            pairs.append((pos, word))
    if not pairs:
        return ""
    pairs.sort(key=lambda item: item[0])
    return " ".join(word for _, word in pairs)


def extract_senior_author(work):
    """Return (author_id, display_name) for the senior (last) author of a work."""
    authorships = work.get("authorships") or []
    if not authorships:
        return None
    chosen = None
    for auth in authorships:
        if auth.get("author_position") == "last":
            chosen = auth
            break
    if chosen is None:
        chosen = authorships[-1]
    author = chosen.get("author") or {}
    author_id = author.get("id")
    if not author_id:
        return None
    short_id = author_id.rstrip("/").rsplit("/", 1)[-1]
    return short_id, author.get("display_name") or short_id


def extract_all_author_ids(work):
    ids = []
    for auth in work.get("authorships") or []:
        author = auth.get("author") or {}
        aid = author.get("id")
        if aid:
            ids.append(aid.rstrip("/").rsplit("/", 1)[-1])
    return ids


def extract_journal(work):
    loc = work.get("primary_location") or {}
    source = loc.get("source") or {}
    return source.get("display_name")


def classify_pediatric_work(work):
    """Classify a work into pediatric_preclinical, pediatric_clinical, mixed_age, or adult_only.

    Returns (pediatric_class, has_experimental_imaging_likely).
    """
    title = work.get("title") or ""
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    concept_names = [
        c.get("display_name", "")
        for c in (work.get("concepts") or [])
        if c.get("display_name")
    ]
    topic_names = [
        t.get("display_name", "")
        for t in (work.get("topics") or [])
        if t.get("display_name")
    ]
    mesh_names = [
        m.get("descriptor_name", "")
        for m in (work.get("mesh") or [])
        if m.get("descriptor_name")
    ]
    mesh_lower = {m.lower() for m in mesh_names}

    text = " ".join([title, abstract, " ".join(concept_names), " ".join(topic_names)])

    has_inherently_ped = bool(INHERENTLY_PEDIATRIC_RE.search(text))
    has_ped_age = bool(PEDIATRIC_AGE_RE.search(text)) or bool(
        mesh_lower & PEDIATRIC_MESH_TERMS
    )
    has_adult_age = bool(ADULT_AGE_RE.search(text)) or bool(
        mesh_lower & ADULT_MESH_TERMS
    )

    preclinical_hits = len(PRECLINICAL_RE.findall(text))
    clinical_hits = len(CLINICAL_RE.findall(text))
    has_imaging = bool(EXPERIMENTAL_IMAGING_RE.search(text))

    is_ped = has_inherently_ped or has_ped_age
    if is_ped and has_adult_age and not has_inherently_ped:
        ped_class = "mixed_age"
    elif is_ped and has_adult_age and has_inherently_ped:
        # e.g., explicitly compares pediatric and adult cohorts of an inherently pediatric tumor
        if re.search(r"\b(?:adult\s+and\s+p(?:a)?ediatric|p(?:a)?ediatric\s+and\s+adult|children\s+and\s+adults)\b", text, re.IGNORECASE):
            ped_class = "mixed_age"
        else:
            ped_class = (
                "pediatric_preclinical"
                if preclinical_hits > 0 and preclinical_hits >= clinical_hits
                else "pediatric_clinical"
            )
    elif is_ped:
        if preclinical_hits > 0 and preclinical_hits >= clinical_hits:
            ped_class = "pediatric_preclinical"
        elif clinical_hits > 0:
            ped_class = "pediatric_clinical"
        else:
            ped_class = "pediatric_preclinical" if has_imaging else "pediatric_clinical"
    elif has_adult_age:
        ped_class = "adult_only"
    else:
        ped_class = "mixed_age"

    return ped_class, has_imaging


def detect_cancer_types(work, seed_cancer=None):
    title = work.get("title") or ""
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    concepts = " ".join(
        c.get("display_name", "") for c in (work.get("concepts") or [])
    )
    text = f"{title} {abstract} {concepts}"
    matched = set()
    if seed_cancer:
        matched.add(seed_cancer)
    for slug, pattern in CANCER_TEXT_PATTERNS.items():
        if pattern.search(text):
            matched.add(slug)
    return sorted(matched)


def build_cancer_filter(terms, year_range=YEAR_RANGE):
    query = "|".join(f'"{term}"' if " " in term else term for term in terms)
    return (
        f"title_and_abstract.search:{query},"
        f"publication_year:{year_range},"
        "open_access.is_oa:true,"
        "has_pmcid:true"
    )


def build_pi_filter(author_id, year_range=YEAR_RANGE):
    return (
        f"authorships.author.id:{author_id},"
        f"publication_year:{year_range},"
        "open_access.is_oa:true,"
        "has_pmcid:true"
    )


def normalize_work_record(work, cancer_types, pi_clusters, source_steps):
    pmcid = extract_pmcid((work.get("ids") or {}).get("pmcid"))
    if not pmcid:
        return None
    ped_class, has_imaging = classify_pediatric_work(work)
    senior = extract_senior_author(work)
    return {
        "pmcid": pmcid,
        "doi": normalize_doi(work.get("doi")),
        "openalex_id": work.get("id"),
        "title": work.get("title") or "",
        "journal": extract_journal(work),
        "publication_year": work.get("publication_year"),
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "cancer_types": sorted(cancer_types),
        "pi_clusters": pi_clusters,
        "senior_author": {"id": senior[0], "name": senior[1]} if senior else None,
        "pediatric_class": ped_class,
        "has_experimental_imaging_likely": has_imaging,
        "source_steps": sorted(source_steps),
    }


def run_discovery(
    client,
    top_papers=1000,
    top_pis=100,
    max_per_pi=40,
    year_range=YEAR_RANGE,
    limit=None,
):
    """Execute the 4-step Handmer-adapted Pediatric Funnel."""
    # Step A: Top-cited OA pediatric oncology papers across 11 cancer types
    per_cancer = max(1, math.ceil(top_papers / len(PEDIATRIC_CANCERS)))
    works_by_pmcid = {}
    cancer_tags = defaultdict(set)
    source_steps = defaultdict(set)

    seed_pmcids = set()
    for slug, terms in PEDIATRIC_CANCERS.items():
        flt = build_cancer_filter(terms, year_range=year_range)
        for work in client.iter_works(flt, max_results=per_cancer):
            pmcid = extract_pmcid((work.get("ids") or {}).get("pmcid"))
            if not pmcid:
                continue
            works_by_pmcid.setdefault(pmcid, work)
            cancer_tags[pmcid].update(detect_cancer_types(work, seed_cancer=slug))
            source_steps[pmcid].add("top_papers")
            seed_pmcids.add(pmcid)

    # Step B: Rank top N senior (last) authors from seed pediatric papers
    pi_citations = Counter()
    pi_paper_counts = Counter()
    pi_names = {}
    for pmcid in seed_pmcids:
        work = works_by_pmcid[pmcid]
        senior = extract_senior_author(work)
        if not senior:
            continue
        pi_id, pi_name = senior
        pi_citations[pi_id] += int(work.get("cited_by_count") or 0)
        pi_paper_counts[pi_id] += 1
        pi_names[pi_id] = pi_name

    ranked_pis = sorted(
        pi_citations.keys(),
        key=lambda pid: (pi_citations[pid], pi_paper_counts[pid], pid),
        reverse=True,
    )[:top_pis]
    top_pi_set = set(ranked_pis)

    # Fetch each top PI's 2016-2026 OA PMC output
    for pi_id in ranked_pis:
        if max_per_pi <= 0:
            break
        flt = build_pi_filter(pi_id, year_range=year_range)
        for work in client.iter_works(flt, max_results=max_per_pi):
            pmcid = extract_pmcid((work.get("ids") or {}).get("pmcid"))
            if not pmcid:
                continue
            works_by_pmcid.setdefault(pmcid, work)
            cancer_tags[pmcid].update(detect_cancer_types(work))
            source_steps[pmcid].add("pi_expansion")

    # Step C & D: Classify, attach PI clusters, deduplicate by PMCID
    cohort = []
    for pmcid, work in works_by_pmcid.items():
        author_ids = extract_all_author_ids(work)
        matched_pis = [
            {"id": pid, "name": pi_names[pid]}
            for pid in dict.fromkeys(aid for aid in author_ids if aid in top_pi_set)
        ]
        record = normalize_work_record(
            work,
            cancer_types=cancer_tags[pmcid],
            pi_clusters=matched_pis,
            source_steps=source_steps[pmcid],
        )
        if record is not None:
            cohort.append(record)

    cohort.sort(
        key=lambda r: (r["cited_by_count"], len(r["pi_clusters"]), r["pmcid"]),
        reverse=True,
    )
    if limit is not None and limit > 0:
        cohort = cohort[:limit]

    class_counts = Counter(r["pediatric_class"] for r in cohort)
    cancer_counts = Counter(ct for r in cohort for ct in r["cancer_types"])
    imaging_count = sum(1 for r in cohort if r["has_experimental_imaging_likely"])

    summary = {
        "total_papers": len(cohort),
        "seed_papers": len(seed_pmcids),
        "top_pis_selected": len(ranked_pis),
        "year_range": year_range,
        "pediatric_class_counts": dict(class_counts),
        "cancer_type_counts": dict(cancer_counts),
        "experimental_imaging_likely_count": imaging_count,
        "top_pis": [
            {
                "id": pid,
                "name": pi_names[pid],
                "seed_citations": pi_citations[pid],
                "seed_papers": pi_paper_counts[pid],
            }
            for pid in ranked_pis
        ],
    }
    return cohort, summary


def main(argv=None, client=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tier1"))
    parser.add_argument("--top-papers", type=int, default=1000)
    parser.add_argument("--top-pis", type=int, default=100)
    parser.add_argument("--max-per-pi", type=int, default=40)
    parser.add_argument("--years", default=YEAR_RANGE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned OpenAlex queries without making network requests",
    )
    args = parser.parse_args(argv)

    if args.top_papers < 1:
        parser.error("--top-papers must be positive")
    if args.top_pis < 0:
        parser.error("--top-pis must be non-negative")
    if args.max_per_pi < 0:
        parser.error("--max-per-pi must be non-negative")

    if args.dry_run:
        per_cancer = max(1, math.ceil(args.top_papers / len(PEDIATRIC_CANCERS)))
        plan = {
            "dry_run": True,
            "out": str(args.out),
            "top_papers": args.top_papers,
            "per_cancer_quota": per_cancer,
            "top_pis": args.top_pis,
            "max_per_pi": args.max_per_pi,
            "year_range": args.years,
            "queries": {
                slug: build_cancer_filter(terms, year_range=args.years)
                for slug, terms in PEDIATRIC_CANCERS.items()
            },
        }
        print(json.dumps(plan, indent=2))
        return plan

    oa = client or OpenAlexClient()
    cohort, summary = run_discovery(
        oa,
        top_papers=args.top_papers,
        top_pis=args.top_pis,
        max_per_pi=args.max_per_pi,
        year_range=args.years,
        limit=args.limit,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "tier1_cohort.json", json.dumps(cohort, indent=2).encode())
    save(args.out / "tier1_summary.json", json.dumps(summary, indent=2).encode())
    print(
        f"Discovered {summary['total_papers']} unique PMCIDs "
        f"({summary['seed_papers']} seed, {summary['top_pis_selected']} top PIs, "
        f"{summary['experimental_imaging_likely_count']} imaging-likely) -> {args.out}"
    )
    return summary


if __name__ == "__main__":
    main()
