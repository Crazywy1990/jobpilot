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

from . import retrieval as rt
from . import search as sm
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


def rag_skill_score(p: Posting, index_path: str, k: int = 4,
                    min_sim: float = 0.25):
    """Retrieval-grounded skill score (Module 3).

    Replaces raw keyword overlap: each JD requirement is matched against the
    resume index semantically. Score = how well requirements are covered by
    actual resume evidence. Returns (points_0_40, evidence_records).
    """
    from .retrieval import evidence_for_jd
    recs = evidence_for_jd(p.description, index_path, k=k, min_sim=min_sim)
    if not recs:
        return None, []
    coverage = sum(r["best_sim"] for r in recs) / len(recs)
    return round(40 * min(coverage * 1.6, 1.0), 1), recs


def heuristic_score_rag(p: Posting, prefs: dict, resume_text: str,
                        index_path: str, k: int = 4, min_sim: float = 0.25):
    """Heuristic score with the skill component replaced by retrieval."""
    fs = heuristic_score(p, prefs, resume_text)
    pts, recs = rag_skill_score(p, index_path, k=k, min_sim=min_sim)
    if pts is None:
        return fs, []
    # recompute: swap keyword skill points for retrieval-grounded points
    old_skill = float(fs.rationale.split("skills ")[1].split("/")[0])
    fs.score = round(fs.score - old_skill + pts, 1)
    fs.rationale = fs.rationale.replace(f"skills {old_skill:.0f}/40",
                                        f"skills(RAG) {pts:.0f}/40")
    uncovered = [r["requirement"][:70] for r in recs if r["best_sim"] == 0.0]
    if uncovered:
        fs.flags.append(f"no_evidence_for_{len(uncovered)}_requirements")
    return fs, recs


def grounded_score(p: Posting, prefs: dict, resume_text: str, index_path: str,
                   k: int = 4, min_sim: float = 0.25, prefer: str = "chroma") -> FitScore:
    """Fit score with the skills component replaced by retrieval coverage.

    Instead of counting shared words between the JD and the resume, we ask:
    for each requirement in this posting, is there resume evidence that
    semantically supports it? Coverage = share of requirements with evidence
    above the similarity threshold. Requirements with no evidence are recorded
    as explicit gaps rather than silently lowering a number.
    """
    base = heuristic_score(p, prefs, resume_text)          # title/location/salary reused
    recs = rt.evidence_for_jd(p.description, index_path, k=k,
                              min_sim=min_sim, prefer=prefer)
    if not recs:
        return base
    supported = [r for r in recs if r["evidence"]]
    coverage = len(supported) / len(recs)
    coverage_pts = 40 * coverage

    # rebuild total: title + coverage + location + salary
    title_pts = float(base.rationale.split("title ")[1].split("/")[0])
    loc_pts = float(base.rationale.split("location ")[1].split("/")[0])
    sal_pts = float(base.rationale.split("salary ")[1].split("/")[0])
    score = round(title_pts + coverage_pts + loc_pts + sal_pts, 1)

    gaps = [r["requirement"] for r in recs if not r["evidence"]]
    flags = list(base.flags)
    # A truncated description contains the company's introduction, not its
    # requirements, so "unsupported requirements" would be counting the wrong
    # thing. Say the description is incomplete instead of implying the resume
    # fell short of it.
    truncated = sm.looks_truncated(p.description)
    if truncated:
        flags.append("description_truncated")
    elif gaps:
        flags.append(f"{len(gaps)}_unsupported_requirements")

    top = max(recs, key=lambda r: r["best_sim"])
    ev_line = ""
    if top["evidence"]:
        ev_line = (f" | top evidence: \"{top['evidence'][0]['text'][:80]}...\" "
                   f"(sim {top['best_sim']})")
    rationale = (f"title {title_pts:.0f}/30, coverage {coverage_pts:.0f}/40 "
                 f"({len(supported)}/{len(recs)} requirements supported), "
                 f"location {loc_pts:.0f}/15, salary {sal_pts:.0f}/15{ev_line}")

    fs = FitScore(posting_id=p.id, score=score, rationale=rationale, flags=flags)
    fs.evidence = recs          # carried forward for tailoring (Module 4) and UI
    return fs


def llm_rationale(p: Posting, prefs: dict, resume_text: str, model: str,
                  evidence: list | None = None) -> str | None:
    """Ask a small model for a 2-sentence fit rationale. Returns None if no key
    or the call fails - the pipeline never depends on it."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    if evidence:
        ev_txt = "\n".join(
            f"- REQUIREMENT: {r['requirement'][:160]}\n  EVIDENCE: "
            + (r["evidence"][0]["text"][:160] if r["evidence"] else "NONE FOUND IN RESUME")
            for r in evidence[:6])
        prompt = (
            "You assess job fit. Use ONLY the retrieved resume evidence below. "
            "If a requirement shows 'NONE FOUND IN RESUME', treat it as a real gap - "
            "never assume the candidate has it. In 2 short sentences, give one "
            "strength (cite the evidence) and one gap.\n\n"
            f"JOB: {p.title} at {p.company}, {p.location}\n\n"
            f"RETRIEVED EVIDENCE PER REQUIREMENT:\n{ev_txt}\n\n"
            f"PREFERENCES: salary_min={prefs.get('salary_min')}, "
            f"arrangement={prefs.get('work_arrangement')}"
        )
    else:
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
                  # Reasoning models think out loud; without this the visible
                  # answer is the model's scratchpad, truncated mid-thought.
                  "reasoning": {"effort": "medium", "exclude": True},
                  "messages": [{"role": "user", "content": prompt}]})
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def rank(postings: list[Posting], prefs: dict, resume_text: str,
         llm_model: str | None = None, llm_top_n: int = 3,
         rag: dict | None = None):
    """Score all postings; optionally ground scoring and rationales in retrieval.

    rag = {"index_path":..., "k":..., "min_sim":..., "backend":...} or None.
    """
    if rag:
        scored = [(p, grounded_score(p, prefs, resume_text, rag["index_path"],
                                     k=rag.get("k", 4), min_sim=rag.get("min_sim", 0.25),
                                     prefer=rag.get("backend", "chroma")))
                  for p in postings]
    else:
        scored = [(p, heuristic_score(p, prefs, resume_text)) for p in postings]
    scored.sort(key=lambda t: t[1].score, reverse=True)
    if llm_model:
        for p, fs in scored[:llm_top_n]:
            r = llm_rationale(p, prefs, resume_text, llm_model,
                              evidence=getattr(fs, "evidence", None))
            if r:
                fs.rationale = r
    return scored
