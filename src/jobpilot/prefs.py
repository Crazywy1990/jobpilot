"""Read, validate, and parse search preferences.

The parser turns a sentence like "senior analytics roles in healthcare,
remote or Pittsburgh, at least 120k" into the same fields the form collects.
It is deliberately pattern matching rather than a model call: the target is a
small typed schema, so the work can be checked, and by the rule this project
uses everywhere else, work that can be checked belongs in code. It also means
setting up JobPilot never depends on a free-tier model being available.

Whatever it finds is shown for confirmation, never applied silently.
"""
from __future__ import annotations

import re

WORK_WORDS = {
    "remote": "remote", "work from home": "remote", "wfh": "remote",
    "hybrid": "hybrid", "onsite": "onsite", "on-site": "onsite",
    "on site": "onsite", "in person": "onsite", "in-person": "onsite",
    "in office": "onsite", "in-office": "onsite",
}

INDUSTRIES = [
    "Healthcare", "Technology", "Finance", "Insurance", "Retail", "Education",
    "Government", "Manufacturing", "Nonprofit", "Energy", "Media",
    "Consulting", "Pharmaceutical", "Logistics", "Telecommunications",
    "Real Estate", "Hospitality", "Transportation", "Biotech", "Legal",
]
INDUSTRY_ALIASES = {
    "health": "Healthcare", "healthcare": "Healthcare", "hospital": "Healthcare",
    "medical": "Healthcare", "tech": "Technology", "software": "Technology",
    "saas": "Technology", "fintech": "Finance", "banking": "Finance",
    "financial": "Finance", "finance": "Finance", "insurance": "Insurance",
    "retail": "Retail", "ecommerce": "Retail", "e-commerce": "Retail",
    "education": "Education", "university": "Education", "edtech": "Education",
    "government": "Government", "public sector": "Government",
    "federal": "Government", "manufacturing": "Manufacturing",
    "nonprofit": "Nonprofit", "non-profit": "Nonprofit", "ngo": "Nonprofit",
    "energy": "Energy", "utilities": "Energy", "oil": "Energy",
    "media": "Media", "consulting": "Consulting", "pharma": "Pharmaceutical",
    "pharmaceutical": "Pharmaceutical", "logistics": "Logistics",
    "supply chain": "Logistics", "telecom": "Telecommunications",
    "real estate": "Real Estate", "hospitality": "Hospitality",
    "transportation": "Transportation", "biotech": "Biotech", "legal": "Legal",
}

ROLE_NOUNS = ("analyst", "engineer", "scientist", "manager", "director",
              "developer", "architect", "consultant", "specialist", "lead",
              "administrator", "designer", "researcher", "coordinator")
SENIORITY = ("senior", "junior", "lead", "principal", "staff", "chief",
             "head of", "associate", "entry level", "entry-level")

COUNTRIES = {"us": "us", "usa": "us", "united states": "us", "america": "us",
             "uk": "gb", "united kingdom": "gb", "britain": "gb",
             "canada": "ca", "australia": "au", "germany": "de",
             "france": "fr", "india": "in", "netherlands": "nl",
             "singapore": "sg", "ireland": "ie", "spain": "es"}

STATE_RE = re.compile(r"\b([A-Z][a-zA-Z.\- ]{2,20}),\s*([A-Z]{2})\b")
MONEY_RE = re.compile(r"\$?\s*(\d{2,3})\s*(?:k\b|,000\b|000\b)|\$\s*(\d{2,3}(?:,\d{3}))",
                      re.I)
FLOOR_WORDS = ("at least", "minimum", "min ", "over ", "above ", "more than",
               "starting at", "no less than", "north of", "80k+", "plus")


STOP_IN_TITLE = {"a", "an", "the", "in", "for", "as", "and", "or", "want",
                 "looking", "seeking", "roles", "role", "jobs", "job", "at",
                 "positions", "position", "to", "of", "any", "some", "my", "i",
                 "remote", "hybrid", "onsite", "on-site", "am", "is", "would",
                 "like", "prefer", "open", "interested", "work", "new"}


def _clean_title(prefix: str, noun: str = "") -> str:
    words = [w for w in prefix.split() if w.lower().strip(",") not in STOP_IN_TITLE]
    parts = words[-2:] + ([noun] if noun else [])
    title = " ".join(p.strip(",.") for p in parts).strip()
    return " ".join(w.capitalize() if w.islower() else w for w in title.split())


def _titles(text: str) -> list[str]:
    """Job titles: a role noun with its modifiers, or "<something> roles"."""
    found, seen = [], set()

    def add(title: str) -> None:
        key = title.lower()
        if title and key not in seen and 1 <= len(title.split()) <= 4:
            seen.add(key)
            found.append(title)

    for m in re.finditer(r"([\w/&+-]+(?:\s+[\w/&+-]+){0,2}\s+)?(" +
                         "|".join(ROLE_NOUNS) + r")s?\b", text, re.I):
        add(_clean_title(m.group(1) or "", m.group(2)))

    # "senior analytics roles", "BI positions" - the noun is generic, so the
    # words in front of it are the title.
    for m in re.finditer(r"([\w/&+-]+(?:\s+[\w/&+-]+){0,2})\s+"
                         r"(?:roles?|positions?|jobs?|openings?)\b", text, re.I):
        add(_clean_title(m.group(1)))

    return found[:5]


def _industries(text: str) -> list[str]:
    low = text.lower()
    out: list[str] = []
    for alias, name in INDUSTRY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}", low) and name not in out:
            out.append(name)
    return out[:5]


def _locations(text: str) -> list[str]:
    out = [f"{c.strip()}, {s}" for c, s in STATE_RE.findall(text)]
    if re.search(r"\bremote\b|work from home|\bwfh\b", text, re.I):
        out.append("Remote")
    seen, uniq = set(), []
    for loc in out:
        if loc.lower() not in seen:
            seen.add(loc.lower())
            uniq.append(loc)
    return uniq[:6]


def _salary(text: str) -> tuple[int | None, int | None]:
    values: list[int] = []
    for m in MONEY_RE.finditer(text):
        raw = m.group(1) or (m.group(2) or "").replace(",", "")[:3]
        if raw:
            values.append(int(raw) * 1000)
    if not values:
        return None, None
    values = sorted(set(values))
    if len(values) >= 2:
        return values[0], values[-1]
    low = text.lower()
    only = values[0]
    if any(w in low for w in FLOOR_WORDS) or "+" in low:
        return only, None
    if any(w in low for w in ("under ", "below ", "up to", "less than", "max ")):
        return None, only
    return only, None


def parse(text: str) -> tuple[dict, list[str]]:
    """Returns (fields found, notes about what could not be found)."""
    fields: dict = {}
    notes: list[str] = []

    if titles := _titles(text):
        fields["target_titles"] = titles
    else:
        notes.append("No job titles recognised - add them yourself.")

    if inds := _industries(text):
        fields["industries"] = inds
    if locs := _locations(text):
        fields["locations"] = locs
    else:
        notes.append("No location found. Write cities as \"Pittsburgh, PA\".")

    arrangement = []
    low = text.lower()
    for word, value in WORK_WORDS.items():
        if word in low and value not in arrangement:
            arrangement.append(value)
    if arrangement:
        fields["work_arrangement"] = arrangement

    for name, code in COUNTRIES.items():
        if re.search(rf"\b{re.escape(name)}\b", low):
            fields["country"] = code
            break

    lo, hi = _salary(text)
    if lo:
        fields["salary_min"] = lo
    if hi:
        fields["salary_max"] = hi
    if not lo and not hi:
        notes.append("No salary found. Try \"at least 120k\" or \"120k to 150k\".")

    return fields, notes


def validate(data: dict) -> tuple[dict, list[str]]:
    """Coerce a submitted preferences object into the shape the pipeline expects."""
    errors: list[str] = []
    out: dict = {}

    out["name"] = str(data.get("name", "")).strip() or "You"

    for key in ("target_titles", "industries", "locations"):
        raw = data.get(key) or []
        if isinstance(raw, str):
            raw = [p.strip() for p in raw.split(",")]
        out[key] = [str(p).strip() for p in raw if str(p).strip()][:12]

    if not out["target_titles"]:
        errors.append("At least one target title is needed - it is 30 of the 100 points.")
    if not out["locations"]:
        errors.append("At least one location is needed. \"Remote\" counts.")

    country = str(data.get("country", "us")).strip().lower() or "us"
    out["country"] = COUNTRIES.get(country, country)[:2]

    raw_arr = data.get("work_arrangement") or []
    if isinstance(raw_arr, str):
        raw_arr = [raw_arr]
    out["work_arrangement"] = [a for a in raw_arr if a in ("remote", "hybrid", "onsite")]

    def money(key):
        v = data.get(key)
        if v in (None, "", "null"):
            return None
        try:
            n = int(float(str(v).replace(",", "").replace("$", "")))
        except ValueError:
            errors.append(f"{key} must be a number.")
            return None
        return n * 1000 if 0 < n < 1000 else n     # "120" means 120,000

    lo, hi = money("salary_min"), money("salary_max")
    if lo and hi and lo > hi:
        errors.append("The salary minimum is above the maximum.")
    if lo:
        out["salary_min"] = lo
    if hi:
        out["salary_max"] = hi

    return out, errors
