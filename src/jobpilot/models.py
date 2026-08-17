"""Core data structures for JobPilot."""
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Posting:
    """A normalized job posting from any source."""
    id: str
    title: str
    company: str
    location: str
    description: str
    url: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    remote: Optional[bool] = None
    posted_date: str = ""          # ISO date string
    source: str = ""               # adzuna | usajobs | cache
    duplicates: list = field(default_factory=list)  # near-identical postings merged in

    def dedupe_key(self) -> str:
        return f"{self.title.strip().lower()}::{self.company.strip().lower()}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FitScore:
    """Result of matching a posting against the user profile (Module 2+)."""
    posting_id: str
    score: float = 0.0             # 0-100
    rationale: str = ""
    flags: list = field(default_factory=list)   # e.g. ["below_salary_range"]
    evidence: list = field(default_factory=list)  # retrieved JD-requirement -> resume evidence
