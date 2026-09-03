"""Job search clients with resilience (Module 2).

Degradation ladder, per Checkpoint 2.1:
  1. call the primary source; on failure or invalid schema, retry once
  2. on second failure, switch to the alternate live source
  3. as last resort, fall back to cached postings marked stale

All sources pass through one normalization + validation layer, so a schema
change is treated the same as a failed source, never as silently bad data.
"""
import json
import os
import time
from pathlib import Path

import requests

from .models import Posting

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/1"
USAJOBS_URL = "https://data.usajobs.gov/api/search"

REQUIRED_FIELDS = ("id", "title", "company")


class SourceError(Exception):
    """A live source failed or returned data we could not validate."""


def looks_truncated(description: str) -> bool:
    """Is this description cut off before the requirements appear?

    Adzuna's free tier returns only the opening of a posting - typically the
    office list, the requisition number and a paragraph about the company -
    and stops mid-sentence. Scoring that produces a confident-looking number
    about a candidate's fit for a company's mission statement, and a gap list
    naming boilerplate as unmet requirements. The honest response is to say
    the description is incomplete, not to score it.
    """
    text = (description or "").strip()
    if not text:
        return True
    # The tell is how it ends, not how long it is: a board that cuts a
    # description leaves an ellipsis, or stops mid-sentence. Length is a bad
    # proxy - a terse posting can be complete, and a long one can still be
    # cut before the requirements.
    if text.endswith(("…", "...", "..")):
        return True
    return not text.rstrip().endswith((".", "!", "?", ":", ";", ")"))


# ---------------------------------------------------------------- validation

def _validate(postings: list[Posting], source: str) -> list[Posting]:
    """Schema gate: every posting must carry the required fields.

    If the majority of a batch fails validation, the source itself is
    considered broken (likely a schema change) and we raise SourceError so
    the ladder moves on instead of feeding bad data downstream.
    """
    good = [p for p in postings if all(getattr(p, f, None) for f in REQUIRED_FIELDS)]
    if postings and len(good) < len(postings) / 2:
        raise SourceError(f"{source}: {len(postings) - len(good)}/{len(postings)} "
                          "postings failed validation - treating source as broken")
    return good


# ------------------------------------------------------------------- sources

def search_cache(cache_path: str, prefs: dict) -> list[Posting]:
    """Offline source. Always available; used as demo data and last resort."""
    raw = json.loads(Path(cache_path).read_text())
    return _validate([Posting(**p) for p in raw], "cache")


def search_adzuna(prefs: dict, results: int = 20, days_back: int = 7) -> list[Posting]:
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not (app_id and app_key):
        raise SourceError("adzuna: credentials missing in .env")
    params = {
        "app_id": app_id, "app_key": app_key,
        "results_per_page": results,
        "what": " ".join(prefs.get("target_titles", [])[:1]),
        "where": prefs.get("locations", [""])[0],
        "max_days_old": days_back,
    }
    try:
        resp = requests.get(ADZUNA_URL.format(country=prefs.get("country", "us")),
                            params=params, timeout=30)
        resp.raise_for_status()
        items = resp.json().get("results", [])
    except (requests.RequestException, ValueError) as e:
        raise SourceError(f"adzuna: {e}") from e
    postings = [Posting(
        id=str(i.get("id", "")),
        title=i.get("title", ""),
        company=(i.get("company") or {}).get("display_name", ""),
        location=(i.get("location") or {}).get("display_name", ""),
        description=i.get("description", ""),
        url=i.get("redirect_url", ""),
        salary_min=i.get("salary_min"), salary_max=i.get("salary_max"),
        posted_date=(i.get("created") or "")[:10], source="adzuna",
    ) for i in items]
    return _validate(postings, "adzuna")


def search_usajobs(prefs: dict, results: int = 20, days_back: int = 7) -> list[Posting]:
    """Alternate live source. Free with registration; works without a key for
    limited use via the public endpoint, but a key is recommended."""
    headers = {"User-Agent": os.getenv("USAJOBS_EMAIL", "jobpilot@example.com")}
    if os.getenv("USAJOBS_API_KEY"):
        headers["Authorization-Key"] = os.getenv("USAJOBS_API_KEY")
    params = {
        "Keyword": " ".join(prefs.get("target_titles", [])[:1]),
        "LocationName": prefs.get("locations", [""])[0],
        "ResultsPerPage": results,
        "DatePosted": days_back,
    }
    try:
        resp = requests.get(USAJOBS_URL, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        items = resp.json().get("SearchResult", {}).get("SearchResultItems", [])
    except (requests.RequestException, ValueError) as e:
        raise SourceError(f"usajobs: {e}") from e
    postings = []
    for it in items:
        d = it.get("MatchedObjectDescriptor", {})
        pay = (d.get("PositionRemuneration") or [{}])[0]
        postings.append(Posting(
            id=str(it.get("MatchedObjectId", "")),
            title=d.get("PositionTitle", ""),
            company=d.get("OrganizationName", ""),
            location=(d.get("PositionLocationDisplay") or ""),
            description=(d.get("UserArea", {}).get("Details", {}).get("JobSummary") or ""),
            url=d.get("PositionURI", ""),
            salary_min=float(pay.get("MinimumRange") or 0) or None,
            salary_max=float(pay.get("MaximumRange") or 0) or None,
            posted_date=(d.get("PublicationStartDate") or "")[:10],
            source="usajobs",
        ))
    return _validate(postings, "usajobs")


# ------------------------------------------------------------ the ladder

LIVE_SOURCES = {"adzuna": search_adzuna, "usajobs": search_usajobs}


def search_with_fallback(prefs: dict, cfg: dict, cache_path: str,
                         log=print) -> tuple[list[Posting], bool]:
    """Run the degradation ladder. Returns (postings, is_fresh)."""
    results = cfg["search"]["results_per_source"]
    days = cfg["search"]["days_back"]
    order = [s for s in cfg["search"]["sources"] if s in LIVE_SOURCES]

    for source in order:
        fn = LIVE_SOURCES[source]
        for attempt in (1, 2):
            try:
                postings = fn(prefs, results, days)
                log(f"  [ok] {source} returned {len(postings)} valid postings")
                return postings, True
            except SourceError as e:
                log(f"  [fail] attempt {attempt} on {source}: {e}")
                if attempt == 1:
                    time.sleep(1)
        log(f"  [ladder] {source} exhausted, moving to next source")

    log("  [ladder] all live sources failed - falling back to cache (STALE data)")
    return search_cache(cache_path, prefs), False


# ------------------------------------------------------------------- dedupe

def dedupe(postings: list[Posting], seen_keys: set[str]):
    new, seen = [], []
    batch: set[str] = set()
    for p in postings:
        k = p.dedupe_key()
        if k in seen_keys or k in batch:
            seen.append(p)
        else:
            batch.add(k)
            new.append(p)
    return new, seen


def load_seen(path: str) -> set[str]:
    p = Path(path)
    return set(json.loads(p.read_text())) if p.exists() else set()


def save_seen(path: str, keys: set[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(sorted(keys), indent=2))
