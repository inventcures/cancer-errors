"""Crossref retraction/errata and PubPeer risk-signal enrichment."""

import argparse
import json
import math
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acquire import save

CROSSREF_WORKS_URL = "https://api.crossref.org/works/"
PUBPEER_SEARCH_URL = "https://pubpeer.com/search?q="
PUBPEER_API_URL = "https://pubpeer.com/v3/publications/"
USER_AGENT = "cancer-errors-audit/1.0 (mailto:acgt0101@gmail.com)"

FIGURE_MENTION_RE = re.compile(
    r"\b(?:fig(?:ure)?s?|images?|panels?|blots?|gels?|western|"
    r"microscop\w*|histolog\w*|duplicat\w*|erroneous\s+image|"
    r"incorrect\s+(?:image|figure|panel))\b",
    re.IGNORECASE,
)

RETRACTION_RE = re.compile(r"\bretract(?:ed|ion)\b", re.IGNORECASE)
EOC_RE = re.compile(r"\bexpression\s+of\s+concern\b", re.IGNORECASE)
CORRECTION_RE = re.compile(
    r"\b(?:correction|errat(?:um|a)|corrigend(?:um|a)|addendum|amendment)\b",
    re.IGNORECASE,
)


class EnrichCache:
    """Thread-safe SQLite cache for Crossref and PubPeer responses."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS enrich_cache (
                source TEXT NOT NULL,
                key TEXT NOT NULL,
                payload TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (source, key)
            )
            """
        )
        self._conn.commit()

    def get(self, source, key):
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM enrich_cache WHERE source = ? AND key = ?",
                (source, key),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, source, key, payload):
        encoded = json.dumps(payload)
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO enrich_cache (source, key, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source, key) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (source, key, encoded, now),
            )
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()


class HttpClient:
    """Polite HTTP JSON client with rate limiting and exponential backoff."""

    def __init__(
        self,
        user_agent=USER_AGENT,
        min_interval=0.1,
        max_retries=3,
        timeout=20,
        opener=None,
        sleep_fn=time.sleep,
    ):
        self.user_agent = user_agent
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._opener = opener
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._last_request = 0.0

    def get_json(self, url):
        for attempt in range(self.max_retries):
            with self._lock:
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
                    self._sleep(2**attempt)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < self.max_retries - 1:
                    self._sleep(2**attempt)
                    continue
                raise


def normalize_doi(doi):
    if not doi:
        return None
    text = str(doi).strip()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    return text or None


def pubpeer_url_for(doi=None, title=None, pmcid=None):
    query = normalize_doi(doi) or pmcid or title or ""
    if not query:
        return None
    return PUBPEER_SEARCH_URL + urllib.parse.quote_plus(str(query))


def parse_crossref_message(message):
    """Extract retraction, correction, expression-of-concern, and citation signals."""
    if not isinstance(message, dict):
        return {
            "crossref_cited_by_count": None,
            "has_retraction": False,
            "has_correction": False,
            "has_expression_of_concern": False,
            "correction_mentions_figure": False,
            "crossref_updates": [],
        }

    cited = message.get("is-referenced-by-count")
    has_retraction = False
    has_correction = False
    has_eoc = False
    correction_mentions_figure = False
    updates = []

    def inspect_text(text, kind_hint=""):
        nonlocal has_retraction, has_correction, has_eoc, correction_mentions_figure
        combined = f"{kind_hint} {text}".strip()
        if RETRACTION_RE.search(combined):
            has_retraction = True
        if EOC_RE.search(combined):
            has_eoc = True
            has_correction = True
        if CORRECTION_RE.search(combined):
            has_correction = True
        if (has_correction or has_retraction or has_eoc) and FIGURE_MENTION_RE.search(
            combined
        ):
            correction_mentions_figure = True

    # Check title/subtitle (e.g., if Crossref prepends "RETRACTED:")
    for field in ("title", "subtitle"):
        vals = message.get(field) or []
        if isinstance(vals, str):
            vals = [vals]
        for val in vals:
            inspect_text(val)

    # Check update-to and updated-by lists
    for list_key in ("update-to", "updated-by"):
        for item in message.get(list_key) or []:
            if not isinstance(item, dict):
                continue
            utype = str(item.get("type") or "")
            label = str(item.get("label") or "")
            doi = item.get("DOI") or item.get("doi")
            updates.append(
                {
                    "field": list_key,
                    "type": utype,
                    "label": label,
                    "doi": doi,
                }
            )
            inspect_text(label, kind_hint=utype)

    # Check relation dict (e.g., is-retracted-by, is-corrected-by, has-expression-of-concern)
    relations = message.get("relation") or {}
    if isinstance(relations, dict):
        for rel_type, rel_items in relations.items():
            rel_lower = rel_type.lower()
            items = rel_items if isinstance(rel_items, list) else []
            if not items:
                continue
            if "retract" in rel_lower:
                has_retraction = True
            if "concern" in rel_lower:
                has_eoc = True
                has_correction = True
            if any(
                tok in rel_lower
                for tok in ("correct", "errat", "corrigend", "update", "amend")
            ):
                has_correction = True
            for entry in items:
                if not isinstance(entry, dict):
                    continue
                updates.append(
                    {
                        "field": "relation",
                        "type": rel_type,
                        "label": entry.get("asserted-by") or "",
                        "doi": entry.get("id"),
                    }
                )
                desc = " ".join(
                    str(v)
                    for k, v in entry.items()
                    if k in ("description", "label", "note") and v
                )
                if desc:
                    inspect_text(desc, kind_hint=rel_type)

    return {
        "crossref_cited_by_count": int(cited) if cited is not None else None,
        "has_retraction": has_retraction,
        "has_correction": has_correction,
        "has_expression_of_concern": has_eoc,
        "correction_mentions_figure": correction_mentions_figure,
        "crossref_updates": updates,
    }


def fetch_crossref(doi, client, cache=None):
    norm = normalize_doi(doi)
    if not norm:
        return parse_crossref_message(None)
    if cache is not None:
        cached = cache.get("crossref", norm.lower())
        if cached is not None:
            return cached

    url = CROSSREF_WORKS_URL + urllib.parse.quote(norm, safe="")
    try:
        payload = client.get_json(url)
        result = parse_crossref_message(payload.get("message"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            result = parse_crossref_message(None)
        else:
            result = {
                **parse_crossref_message(None),
                "crossref_error": f"HTTP {exc.code}",
            }
    except (OSError, ValueError) as exc:
        result = {
            **parse_crossref_message(None),
            "crossref_error": str(exc),
        }

    if cache is not None and "crossref_error" not in result:
        cache.set("crossref", norm.lower(), result)
    return result


def fetch_pubpeer(doi, title, pmcid, client, cache=None, check_live=True):
    url = pubpeer_url_for(doi=doi, title=title, pmcid=pmcid)
    norm = normalize_doi(doi)
    base = {
        "pubpeer_url": url,
        "pubpeer_comments": None,
        "pubpeer_status": "skipped",
    }
    if not norm or not check_live:
        return base

    if cache is not None:
        cached = cache.get("pubpeer", norm.lower())
        if cached is not None:
            return cached

    api_url = (
        PUBPEER_API_URL
        + urllib.parse.quote(norm, safe="")
        + "?devkey=PubMed"
    )
    try:
        payload = client.get_json(api_url)
        pubs = payload.get("publications") if isinstance(payload, dict) else None
        if isinstance(pubs, list) and pubs:
            pub = pubs[0]
            comments = int(pub.get("total_comments") or 0)
            canonical_url = pub.get("url") or url
            result = {
                "pubpeer_url": canonical_url,
                "pubpeer_comments": comments,
                "pubpeer_status": "found" if comments > 0 else "not_found",
            }
        elif isinstance(payload, dict) and "total_comments" in payload:
            comments = int(payload.get("total_comments") or 0)
            result = {
                "pubpeer_url": payload.get("url") or url,
                "pubpeer_comments": comments,
                "pubpeer_status": "found" if comments > 0 else "not_found",
            }
        else:
            result = {
                "pubpeer_url": url,
                "pubpeer_comments": 0,
                "pubpeer_status": "not_found",
            }
        if cache is not None:
            cache.set("pubpeer", norm.lower(), result)
        return result
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            result = {
                "pubpeer_url": url,
                "pubpeer_comments": 0,
                "pubpeer_status": "not_found",
            }
            if cache is not None:
                cache.set("pubpeer", norm.lower(), result)
            return result
        return {
            "pubpeer_url": url,
            "pubpeer_comments": None,
            "pubpeer_status": "unavailable",
        }
    except (OSError, ValueError):
        return {
            "pubpeer_url": url,
            "pubpeer_comments": None,
            "pubpeer_status": "unavailable",
        }


def compute_priority_score(record):
    """Compute a deterministic audit priority score for a paper."""
    citations = max(
        int(record.get("cited_by_count") or 0),
        int(record.get("crossref_cited_by_count") or 0),
    )
    citation_score = min(30.0, 6.0 * math.log1p(max(0, citations)))

    ped_class = record.get("pediatric_class") or "unknown"
    ped_bonus = {
        "pediatric_preclinical": 25.0,
        "mixed_age": 12.0,
        "pediatric_clinical": 8.0,
        "adult_only": 0.0,
    }.get(ped_class, 0.0)

    imaging_bonus = 10.0 if record.get("has_experimental_imaging_likely") else 0.0

    pi_clusters = record.get("pi_clusters") or []
    cluster_bonus = min(15.0, 5.0 * len(pi_clusters))

    risk_bonus = 0.0
    if record.get("has_retraction"):
        risk_bonus += 35.0
    if record.get("has_expression_of_concern"):
        risk_bonus += 25.0
    if record.get("has_correction"):
        risk_bonus += 15.0
    if record.get("correction_mentions_figure"):
        risk_bonus += 20.0
    pubpeer_comments = record.get("pubpeer_comments") or 0
    if pubpeer_comments > 0:
        risk_bonus += 20.0 + min(15.0, 3.0 * pubpeer_comments)

    return round(
        citation_score + ped_bonus + imaging_bonus + cluster_bonus + risk_bonus, 2
    )


def enrich_cohort(
    cohort,
    client=None,
    cache=None,
    check_pubpeer=True,
    workers=4,
):
    """Enrich a list of cohort paper dicts with Crossref + PubPeer risk signals."""
    http = client or HttpClient()

    def _enrich_one(paper):
        enriched = dict(paper)
        doi = paper.get("doi")
        cr = fetch_crossref(doi, http, cache=cache)
        pp = fetch_pubpeer(
            doi=doi,
            title=paper.get("title"),
            pmcid=paper.get("pmcid"),
            client=http,
            cache=cache,
            check_live=check_pubpeer,
        )
        enriched.update(cr)
        enriched.update(pp)
        enriched["priority_score"] = compute_priority_score(enriched)
        return enriched

    if workers <= 1 or len(cohort) <= 1:
        results = [_enrich_one(p) for p in cohort]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_enrich_one, cohort))

    results.sort(
        key=lambda r: (r["priority_score"], r.get("cited_by_count") or 0, r.get("pmcid") or ""),
        reverse=True,
    )
    return results


def main(argv=None, client=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path, help="Input cohort JSON from discover.py")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output enriched JSON path (default: <cohort_dir>/tier1_enriched.json)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="SQLite cache path (default: <out_dir>/enrich_cache.sqlite)",
    )
    parser.add_argument(
        "--skip-pubpeer",
        action="store_true",
        help="Only construct PubPeer URLs without live PubPeer API lookups",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    out_path = args.out or (args.cohort.parent / "tier1_enriched.json")
    cache_path = args.cache or (out_path.parent / "enrich_cache.sqlite")

    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    if args.limit is not None and args.limit > 0:
        cohort = cohort[: args.limit]

    cache = EnrichCache(cache_path)
    try:
        enriched = enrich_cohort(
            cohort,
            client=client,
            cache=cache,
            check_pubpeer=not args.skip_pubpeer,
            workers=max(1, args.workers),
        )
    finally:
        cache.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save(out_path, json.dumps(enriched, indent=2).encode())
    flagged = sum(
        1
        for r in enriched
        if r.get("has_retraction")
        or r.get("has_correction")
        or (r.get("pubpeer_comments") or 0) > 0
    )
    print(f"Enriched {len(enriched)} papers ({flagged} with risk signals) -> {out_path}")
    return enriched


if __name__ == "__main__":
    main()
