"""Tree-of-Thought resume tailoring (Module 4).

Implements the design submitted in Checkpoint 4.1:

  thought  = one tailoring strategy (a short plan for presenting the candidate)
  node     = posting + retrieved evidence + strategy + draft so far
  branch   = an alternative strategy for the same posting
  depth    = level 1 strategy, level 2 draft written from it
  search   = BFS with breadth limit b = 3 (beam search in practice)

Evaluation runs in two stages, and the order is the point:

  Stage 1 (no model): grounding gate + requirement coverage. These are the only
    checks allowed to REMOVE a branch. A draft containing a claim with no
    supporting resume evidence is dropped outright - truthfulness is a gate,
    not a score.
  Stage 2 (model): a critic ranks the survivors and votes. The critic can only
    reorder what stage 1 left alive, so a weak evaluator cannot silently
    discard the best branch.

Ties: higher coverage, then shorter draft, then hand both to the user.
Every branch is logged with its scores and the reason it was cut.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import requests

from . import retrieval as rt

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass
class Branch:
    """One node of the tree at draft depth."""
    id: str
    strategy: str
    draft: str = ""
    supported_claims: int = 0
    total_claims: int = 0
    unsupported: list = field(default_factory=list)
    coverage: float = 0.0
    requirements_hit: int = 0
    requirements_total: int = 0
    words: int = 0
    status: str = "open"          # open | pruned | ranked | winner
    cut_reason: str = ""
    rank: int | None = None

    def to_row(self) -> dict:
        return {
            "id": self.id, "strategy": self.strategy, "status": self.status,
            "cut_reason": self.cut_reason, "coverage": round(self.coverage, 2),
            "requirements": f"{self.requirements_hit}/{self.requirements_total}",
            "claims": f"{self.supported_claims}/{self.total_claims}",
            "words": self.words, "rank": self.rank,
        }


# ------------------------------------------------------------------ LM calls

def _call(model: str, prompt: str, max_tokens: int = 700) -> str | None:
    """One OpenRouter call. Returns None on any failure - the caller decides."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        r = requests.post(OPENROUTER_URL, timeout=90,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "max_tokens": max_tokens,
                                "reasoning": {"effort": "medium", "exclude": True},
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def propose_strategies(posting, evidence: list[dict], model: str, b: int = 3) -> list[str]:
    """Level 1: ask for b DISTINCT strategies in ONE call (propose, not sample).

    Sampling b times independently tends to return the same obvious framing b
    times; proposing them together forces the model to differentiate.
    """
    supported = [r for r in evidence if r["evidence"]]
    ev_txt = "\n".join(f"- {r['evidence'][0]['text'][:140]}" for r in supported[:6])
    prompt = (
        f"You are planning how to tailor a resume for this job.\n\n"
        f"JOB: {posting.title} at {posting.company}\n"
        f"KEY REQUIREMENTS: {'; '.join(r['requirement'][:90] for r in evidence[:5])}\n\n"
        f"CANDIDATE EVIDENCE (the only material you may use):\n{ev_txt}\n\n"
        f"Propose exactly {b} DIFFERENT strategies for presenting this candidate. "
        f"Each strategy is one sentence naming what to lead with and how to frame it. "
        f"They must differ in emphasis, not wording. "
        f"Return them as a numbered list, nothing else."
    )
    out = _call(model, prompt, max_tokens=400)
    if not out:
        return []
    strategies = [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip()
                  for ln in out.splitlines() if re.match(r"^\s*\d+[.)]", ln)]
    return strategies[:b]


def write_draft(posting, evidence: list[dict], strategy: str, model: str,
                max_words: int) -> str | None:
    """Level 2: write one draft from one strategy."""
    supported = [r for r in evidence if r["evidence"]]
    ev_txt = "\n".join(f"- {r['evidence'][0]['text'][:160]}" for r in supported[:8])
    prompt = (
        f"Write tailored resume bullets for this job, following the strategy exactly.\n\n"
        f"JOB: {posting.title} at {posting.company}\n"
        f"STRATEGY: {strategy}\n\n"
        f"APPROVED EVIDENCE - you may reorder, reframe, and rephrase these, but you "
        f"may NOT introduce any tool, skill, employer, or metric that is not here:\n{ev_txt}\n\n"
        f"Write 4-6 bullets, under {max_words} words total. Output bullets only."
    )
    return _call(model, prompt, max_tokens=600)


# -------------------------------------------------- stage 1: deterministic

STOP = set("a an and are as at be by for from has in is it of on or the to with will "
           "using used across into their they this that i my me we our".split())


def _content_terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z][a-zA-Z+#.]{2,}", text.lower())
            if w not in STOP}


def grounding_check(draft: str, index_path: str, cfg_r: dict) -> tuple[int, int, list[str]]:
    """Verify each drafted bullet against the resume index.

    A bullet is supported when its best match in the resume index clears the
    same similarity floor used for scoring. Anything below that is an
    unsupported claim, which is a hard failure rather than a lower score.
    """
    bullets = [b.strip(" -*\t") for b in draft.splitlines() if len(b.split()) >= 4]
    store, _ = rt.open_store(index_path, cfg_r.get("backend", "chroma"))
    supported, unsupported = 0, []
    for b in bullets:
        hits = store.query(b, k=cfg_r.get("k", 4))
        best = max((h["sim"] for h in hits), default=0.0)
        if best >= cfg_r.get("min_sim", 0.25):
            supported += 1
        else:
            unsupported.append(b[:90])
    return supported, len(bullets), unsupported


def coverage_check(draft: str, evidence: list[dict], thresh: float = 0.4) -> tuple[int, int]:
    """How many SUPPORTED requirements does this draft actually surface?

    A requirement counts as covered when the draft carries the resume evidence
    that supports it, not when the draft happens to echo the posting's wording.
    Matching against the evidence rather than the raw requirement is what keeps
    this honest: repeating the job ad back is not the same as showing relevant
    experience.

    Only requirements with resume evidence count in the denominator, so the
    agent is never penalised for omitting something the candidate lacks.
    """
    supported_reqs = [r for r in evidence if r["evidence"]]
    if not supported_reqs:
        return 0, 0
    draft_terms = _content_terms(draft)
    hit = 0
    for r in supported_reqs:
        ev_terms = _content_terms(r["evidence"][0]["text"])
        if ev_terms and len(ev_terms & draft_terms) / len(ev_terms) >= thresh:
            hit += 1
    return hit, len(supported_reqs)


# --------------------------------------------------------- stage 2: critic

def critic_vote(posting, branches: list[Branch], model: str) -> int | None:
    """Rank survivors and vote for one. Returns index into branches, or None."""
    if len(branches) == 1:
        return 0
    listing = "\n\n".join(
        f"DRAFT {i + 1} (strategy: {b.strategy[:90]}):\n{b.draft[:700]}"
        for i, b in enumerate(branches))
    prompt = (
        f"You are choosing between tailored resume drafts for this job.\n\n"
        f"JOB: {posting.title} at {posting.company}\n\n{listing}\n\n"
        f"Judge on: specificity (concrete results beat vague claims), ordering "
        f"(most relevant first), and concision. Do NOT reward confident wording "
        f"that lacks detail. Reply with only the number of the best draft."
    )
    out = _call(model, prompt, max_tokens=120)
    if not out:
        return None
    m = re.search(r"\d+", out)
    if not m:
        return None
    idx = int(m.group()) - 1
    return idx if 0 <= idx < len(branches) else None


# ------------------------------------------------------------- the BFS loop

def tailor(posting, evidence: list[dict], cfg: dict, log=print,
           generator=None) -> tuple[Branch | None, list[Branch]]:
    """Run the tree for one posting. Returns (winner, all_branches).

    `generator` lets tests inject deterministic strategies/drafts instead of
    calling a model.
    """
    tcfg = cfg.get("tot", {})
    b_limit = tcfg.get("breadth", 3)
    max_words = tcfg.get("max_words", 200)
    min_cov = tcfg.get("min_coverage", 0.5)
    gen_model = cfg["models"].get("tailor", cfg["models"]["rationale"])
    critic_model = cfg["models"].get("critic", gen_model)
    index_path = cfg["retrieval"]["index_path"]

    # ---- level 1: strategies (one call)
    if generator:
        strategies = generator.strategies(posting, evidence, b_limit)
    else:
        strategies = propose_strategies(posting, evidence, gen_model, b_limit)
    if not strategies:
        log("  [tot] no strategies returned - falling back to a single draft")
        strategies = ["Lead with the most relevant supported experience."]
    log(f"  [tot] {len(strategies)} strategies proposed")
    for i, s in enumerate(strategies, 1):
        log(f"        {i}. {s[:100]}")

    branches: list[Branch] = []
    survivors: list[Branch] = []

    # ---- level 2: one draft per strategy, checked as it arrives
    for i, strat in enumerate(strategies, 1):
        br = Branch(id=f"b{i}", strategy=strat)
        draft = (generator.draft(posting, evidence, strat, max_words) if generator
                 else write_draft(posting, evidence, strat, gen_model, max_words))
        if not draft:
            br.status, br.cut_reason = "pruned", "no draft returned"
            branches.append(br)
            continue
        br.draft = draft
        br.words = len(draft.split())

        sup, total, unsup = grounding_check(draft, index_path, cfg["retrieval"])
        br.supported_claims, br.total_claims, br.unsupported = sup, total, unsup
        hit, tot_reqs = coverage_check(draft, evidence)
        br.requirements_hit, br.requirements_total = hit, tot_reqs
        br.coverage = (hit / tot_reqs) if tot_reqs else 0.0

        if unsup:
            br.status = "pruned"
            br.cut_reason = f"unsupported claim: \"{unsup[0][:60]}\""
            log(f"  [tot] {br.id} PRUNED - {br.cut_reason}")
        elif br.coverage < min_cov:
            br.status = "pruned"
            br.cut_reason = (f"coverage {br.coverage:.0%} below {min_cov:.0%} "
                             f"({hit}/{tot_reqs} requirements)")
            log(f"  [tot] {br.id} PRUNED - {br.cut_reason}")
        else:
            br.status = "ranked"
            survivors.append(br)
            log(f"  [tot] {br.id} kept - coverage {hit}/{tot_reqs}, "
                f"{sup}/{total} claims grounded, {br.words} words")
        branches.append(br)

        # early stop: first draft already perfect on both checks
        if (tcfg.get("early_stop", True) and br.status == "ranked"
                and br.coverage >= 1.0 and not unsup):
            log("  [tot] early stop - first draft covers every supported requirement")
            br.status = "winner"
            br.rank = 1
            return br, branches

    if not survivors:
        log("  [tot] every branch pruned - nothing to show the user")
        return None, branches

    # ---- selection
    if len(survivors) > 1:
        pick = (generator.vote(survivors) if generator
                else critic_vote(posting, survivors, critic_model))
        if pick is None:
            log("  [tot] critic unavailable - falling back to coverage, then length")
            survivors.sort(key=lambda x: (-x.coverage, x.words))
            pick = 0
        else:
            log(f"  [tot] critic voted for {survivors[pick].id}")
    else:
        pick = 0

    winner = survivors[pick]
    # tie-break check: another survivor equal on coverage AND length
    ties = [s for s in survivors
            if s is not winner and s.coverage == winner.coverage and s.words == winner.words]
    if ties:
        log(f"  [tot] tie on coverage and length with {ties[0].id} - "
            "both will be shown to the user")
    winner.status, winner.rank = "winner", 1
    for j, s in enumerate([x for x in survivors if x is not winner], start=2):
        s.rank = j
    return winner, branches
