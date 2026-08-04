"""Fit scoring (Module 2).

Two layers, per the right-sizing rule from Checkpoint 2.1:
  1. Heuristic scorer - plain code, no model. Deterministic, free, always on.
     Scores title match, skill overlap, location/remote fit, salary fit.
  2. LLM rationale - optional. If OPENROUTER_API_KEY is set, a model writes a
     short fit rationale for the TOP postings only (cheap, few calls).

Postings that conflict with preferences are flagged, not dropped - the human
decides. This feeds the 'ask the user' step in the reasoning loop.
"""
import os
import re

import requests

from .models import Posting, FitScore

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

STOPWORDS = set("a an and are as at be by for from has in is it of on or the to with will".split())


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z][a-zA-Z+#.]*", text.lower()) if w not in STOPWORDS}


def heuristic_score(p: Posting, prefs: dict, resume_text: str) -> FitScore:
    flags = []
    # Title match (0-30)
    title_t = _tokens(p.title)
    best = max((len(_tokens(t) & title_t) / max(len(_tokens(t)), 1)
                for t in prefs.get("target_titles", [""])), default=0)
    title_pts = 30 * best
    # Skill/description overlap with resume (0-40)
    desc_t = _tokens(p.description)
    resume_t = _tokens(resume_text)
    overlap = len(desc_t & resume_t) / max(len(desc_t), 1)
    skill_pts = 40 * min(overlap * 2.5, 1.0)   # ~40% overlap saturates
    # Location / work arrangement (0-15)
    loc_pts = 0.0
    wants_remote = "remote" in [w.lower() for w in prefs.get("work_arrangement", [])]
    if p.remote and wants_remote:
        loc_pts = 15
    elif any(loc.split(",")[0].lower() in p.location.lower()
             for loc in prefs.get("locations", [])):
        loc_pts = 15
    elif wants_remote and "remote" in p.location.lower():
        loc_pts = 15
    else:
        flags.append("location_mismatch")
    # Salary (0-15)
    sal_pts = 7.5  # unknown salary: neutral
    smin, smax = prefs.get("salary_min"), prefs.get("salary_max")
    if p.salary_max and smin and p.salary_max < smin:
        sal_pts = 0
        flags.append("below_salary_range")
    elif p.salary_min and smin and p.salary_min >= smin:
        sal_pts = 15
    score = round(title_pts + skill_pts + loc_pts + sal_pts, 1)
    rationale = (f"title {title_pts:.0f}/30, skills {skill_pts:.0f}/40, "
                 f"location {loc_pts:.0f}/15, salary {sal_pts:.0f}/15")
    return FitScore(posting_id=p.id, score=score, rationale=rationale, flags=flags)


def llm_rationale(p: Posting, prefs: dict, resume_text: str, model: str) -> str | None:
    """Ask a small model for a 2-sentence fit rationale. Returns None if no key
    or the call fails - the pipeline never depends on it."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    prompt = (
        "You assess job fit. In 2 short sentences, explain how well this job matches "
        "the candidate. Mention one strength and one gap. Be specific and honest.\n\n"
        f"JOB: {p.title} at {p.company}, {p.location}. {p.description[:800]}\n\n"
        f"CANDIDATE RESUME (excerpt): {resume_text[:800]}\n\n"
        f"CANDIDATE PREFERENCES: titles={prefs.get('target_titles')}, "
        f"salary_min={prefs.get('salary_min')}, arrangement={prefs.get('work_arrangement')}"
    )
    try:
        resp = requests.post(OPENROUTER_URL, timeout=60,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "max_tokens": 600,
                  "reasoning": {"effort": "medium", "exclude": True},
                  "messages": [{"role": "user", "content": prompt}]})
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def rank(postings: list[Posting], prefs: dict, resume_text: str,
         llm_model: str | None = None, llm_top_n: int = 3):
    """Score all postings heuristically; add LLM rationale for the top N."""
    scored = [(p, heuristic_score(p, prefs, resume_text)) for p in postings]
    scored.sort(key=lambda t: t[1].score, reverse=True)
    if llm_model:
        for p, fs in scored[:llm_top_n]:
            r = llm_rationale(p, prefs, resume_text, llm_model)
            if r:
                fs.rationale = r
    return scored
