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
import time
from dataclasses import dataclass, field

import requests

from . import retrieval as rt

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

META_MARKERS = (
    "evidence:", "rule ", "i need to", "i must", "i can say", "however",
    "count words", "bullet 1", "bullet 2", "the strategy says", "so i cannot",
    "wait", "let me", "first evidence", "second evidence",
)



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
    removed: int = 0              # bullets dropped by repair
    rank: int | None = None

    def grounded_ratio(self) -> float:
        return (self.supported_claims / self.total_claims) if self.total_claims else 0.0

    def to_row(self) -> dict:
        return {
            "id": self.id, "strategy": self.strategy, "status": self.status,
            "cut_reason": self.cut_reason, "coverage": round(self.coverage, 2),
            "requirements": f"{self.requirements_hit}/{self.requirements_total}",
            "claims": f"{self.supported_claims}/{self.total_claims}",
            "words": self.words, "rank": self.rank, "removed": self.removed,
        }


# ------------------------------------------------------------------ LM calls

_CALL_FAILURES: list[str] = []
_LAST_TRUNCATED: list[bool] = []


def last_call_failure() -> str | None:
    """The most recent reason a model call returned nothing, if any."""
    return _CALL_FAILURES[-1] if _CALL_FAILURES else None


def last_call_truncated() -> bool:
    """Whether the most recent answer was cut off by the token limit."""
    return bool(_LAST_TRUNCATED and _LAST_TRUNCATED[-1])


def _call(model: str, prompt: str, max_tokens: int = 700) -> str | None:
    """One OpenRouter call. Returns None on any failure - the caller decides.

    The reason is recorded rather than discarded. Swallowing it silently
    made a dead API key look identical to a model that produced nothing
    usable, and the two need completely different responses from me.
    """
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        _CALL_FAILURES.append("OPENROUTER_API_KEY is not set")
        return None
    # A free-tier model that is briefly overloaded returns 502 and then works
    # again seconds later. Without a retry that transient blip is recorded as
    # a pruned branch, which reads like the draft was rejected on merit. The
    # job boards already retry; model calls should too.
    for attempt in (1, 2, 3):
        out = _call_once(model, prompt, max_tokens, key)
        if out is not None:
            return out
        last = _CALL_FAILURES[-1] if _CALL_FAILURES else ""
        transient = any(code in last for code in ("429", "500", "502", "503", "504")) \
            or "Timeout" in last or "Connection" in last
        if not transient or attempt == 3:
            return None
        time.sleep(2 * attempt)
    return None


def _call_once(model: str, prompt: str, max_tokens: int, key: str) -> str | None:
    try:
        r = requests.post(OPENROUTER_URL, timeout=90,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "max_tokens": max_tokens,
                                "reasoning": {"effort": "medium", "exclude": True},
                                "messages": [{"role": "user", "content": prompt}]})
        if r.status_code != 200:
            detail = ""
            try:
                detail = str(r.json().get("error", {}).get("message", ""))[:160]
            except Exception:
                detail = r.text[:160]
            _CALL_FAILURES.append(f"HTTP {r.status_code} from {model}: {detail}")
            return None
        body = r.json()
        if "choices" not in body or not body["choices"]:
            err = str(body.get("error", body))[:160]
            _CALL_FAILURES.append(f"{model} returned no choices: {err}")
            return None
        text = (body["choices"][0].get("message", {}).get("content") or "").strip()
        if not text:
            reason = body["choices"][0].get("finish_reason", "unknown")
            _CALL_FAILURES.append(
                f"{model} returned empty content (finish_reason={reason}); "
                f"the model may have spent its budget on hidden reasoning")
            return None
        # A truncated answer ends mid-sentence. Left alone it becomes a resume
        # bullet reading "Designed executive Tableau dashboards consumed",
        # which passes every check because the words are all real.
        _LAST_TRUNCATED.append(body["choices"][0].get("finish_reason") == "length")
        return text
    except Exception as e:
        _CALL_FAILURES.append(f"{type(e).__name__} calling {model}: {str(e)[:160]}")
        return None


DEFAULT_STRATEGIES = [
    "Lead with the single strongest piece of evidence and mirror the posting's "
    "own language for that skill.",
    "Lead with breadth of tooling, showing the range of platforms the candidate "
    "has actually used.",
    "Lead with business impact and the audiences served, keeping tools secondary.",
]

STRATEGY_VERBS = ("lead", "open", "emphas", "highlight", "frame", "focus",
                  "position", "start", "prioritis", "prioritiz", "foreground")


def _valid_strategy(text: str, evidence_text: str) -> bool:
    """A strategy is an instruction, not narration and not the evidence itself."""
    t = text.strip().lower()
    if not (6 <= len(t.split()) <= 45):
        return False
    if any(m in t for m in META_MARKERS):
        return False
    if not any(v in t for v in STRATEGY_VERBS):
        return False
    ev_words = set(evidence_text.lower().split())
    t_words = set(t.split())
    if t_words and len(t_words & ev_words) / len(t_words) > 0.7:
        return False                      # the model just echoed the evidence back
    return True


def propose_strategies(posting, evidence: list[dict], model: str, b: int = 3,
                       log=print) -> list[str]:
    """Level 1: ask for b DISTINCT strategies in ONE call (propose, not sample).

    Asked for as JSON, because free reasoning models narrate when left to
    free-form output and the narration is indistinguishable from content once
    it reaches a parser. Anything that comes back is validated as an actual
    instruction; if the model will not comply, fixed strategies are used so the
    tree still has genuine alternatives to compare.
    """
    supported = [r for r in evidence if r["evidence"]]
    ev_txt = "\n".join(f"- {r['evidence'][0]['text'][:140]}" for r in supported[:6])
    prompt = (
        f"JOB: {posting.title} at {posting.company}\n"
        f"KEY REQUIREMENTS: {'; '.join(r['requirement'][:90] for r in evidence[:5])}\n\n"
        f"CANDIDATE EVIDENCE:\n{ev_txt}\n\n"
        f"Give {b} different strategies for presenting this candidate. Each is one "
        f"sentence starting with a verb such as \"Lead with\" or \"Emphasise\", saying "
        f"what to put first and how to frame it. They must differ in emphasis.\n"
        f"Do not restate the evidence. Do not explain yourself.\n"
        f'OUTPUT: a JSON array of {b} strings and nothing else, e.g. ["Lead with ...", "..."]'
    )
    out = _call(model, prompt, max_tokens=500)
    candidates: list[str] = []
    if out:
        m = re.search(r"\[.*\]", out, re.S)
        if m:
            try:
                parsed = json.loads(m.group())
                candidates = [str(x) for x in parsed if isinstance(x, (str, int))]
            except Exception:
                candidates = []
        if not candidates:                     # fall back to line parsing
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            candidates = [re.sub(r'^\s*(?:[-*\u2022]|\d+[.)])\s*', "", ln).strip(' ",')
                          for ln in lines]

    valid = [c for c in candidates if _valid_strategy(c, ev_txt)]
    if len(valid) < 2:
        why = last_call_failure() if not candidates else None
        log(f"  [tot] model returned {len(valid)} usable strategies - "
            "using fixed strategies so the branches stay genuinely different")
        if why:
            log(f"  [tot] the call itself failed: {why}")
        valid = DEFAULT_STRATEGIES[:]
    return valid[:b]


def write_draft(posting, evidence: list[dict], strategy: str, model: str,
                max_words: int) -> str | None:
    """Level 2: write one draft from one strategy."""
    supported = [r for r in evidence if r["evidence"]]
    ev_txt = "\n".join(f"- {r['evidence'][0]['text'][:160]}" for r in supported[:8])
    prompt = (
        f"Rewrite the candidate's existing experience for this job. You are editing, "
        f"not writing a new resume.\n\n"
        f"JOB: {posting.title} at {posting.company}\n"
        f"STRATEGY: {strategy}\n\n"
        f"APPROVED EVIDENCE (the complete set of facts you may use):\n{ev_txt}\n\n"
        f"HARD RULES:\n"
        f"1. Every bullet must correspond to ONE item of approved evidence above. "
        f"Do not merge several items into one bullet.\n"
        f"2. Never state a number, percentage, or time period that does not appear "
        f"in the evidence. No invented impact figures.\n"
        f"3. Never name a tool, employer, or industry term that is absent from the "
        f"evidence, even if the job asks for it.\n"
        f"4. If the evidence does not cover something the job wants, leave it out. "
        f"A shorter honest draft is better than a complete invented one.\n\n"
        f"Write one bullet per evidence item you use, at most {max_words} words "
        f"total, each under 25 words.\n"
        f"OUTPUT FORMAT: only lines starting with \"- \". No numbering, no preamble, "
        f"no explanation of your choices, no commentary after the bullets."
    )
    return _call(model, prompt, max_tokens=900)



def clean_draft(text: str) -> str:
    """Keep the bullets, discard everything else.

    Reasoning models often narrate before answering, and that narration
    arrives in the message body. Treating those lines as resume bullets
    inflates the claim count and lets a rambling draft outrank a clean one,
    so the text is filtered before any scoring happens.

    Repeated bullets are dropped for a different reason: evidence is
    retrieved per requirement, so one resume line can be the best match for
    two requirements and come back twice. A duplicate is not a second
    claim - counting it would inflate coverage, and printing it would put
    the same sentence twice in a finished resume.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    marked = [ln for ln in lines if re.match(r"^\s*[-*\u2022]", ln)]
    candidates = marked or lines
    out = []
    seen: set[str] = set()
    for ln in candidates:
        body = re.sub(r"^\s*[-*\u2022]\s*", "", ln)
        body = re.sub(r"^\s*\d+[.)]\s*", "", body).strip()   # strip "1." numbering
        low = body.lower()
        if any(m in low for m in META_MARKERS):
            continue
        if len(body.split()) < 4 or len(body.split()) > 45:
            continue
        if body.endswith(":"):
            continue
        key = re.sub(r"[^a-z0-9 ]", "", body.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(f"- {body}")
    return "\n".join(out)


# -------------------------------------------------- stage 1: deterministic

STOP = set("a an and are as at be by for from has in is it of on or the to with will "
           "using used across into their they this that i my me we our".split())


def _content_terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z][a-zA-Z+#.]{2,}", text.lower())
            if w not in STOP}


def _spans(bullet: str) -> list[str]:
    """Candidate spans of one bullet to match against the resume.

    A drafted bullet is usually longer than the resume line it came from,
    because it absorbs the posting's vocabulary. Matching the whole bullet
    therefore dilutes the signal - the same dilution problem that makes
    overloaded resume bullets retrieve badly. Matching the strongest span
    instead keeps a legitimate rephrasing from looking invented.
    """
    b = bullet.strip()
    out = [b]
    first_clause = re.split(r",| to | for | that | which | using ", b)[0]
    if len(first_clause.split()) >= 4:
        out.append(first_clause)
    words = b.split()
    if len(words) > 12:
        out.append(" ".join(words[:12]))
    return out


def invented_numbers(bullet: str, resume_text: str) -> list[str]:
    """Numbers in a draft that do not appear in the resume.

    Fabricated metrics ("reduced effort by 40%") are the most damaging kind of
    embellishment and the easiest to catch exactly, so they are checked with
    string comparison rather than similarity.
    """
    src = set(re.findall(r"\d+(?:\.\d+)?", resume_text))
    found = re.findall(r"\d+(?:\.\d+)?\s*%|\d+(?:\.\d+)?x|\b\d{2,}\b", bullet)
    bad = []
    for f in found:
        digits = re.sub(r"[^0-9.]", "", f)
        if digits and digits not in src:
            bad.append(f.strip())
    return bad


def grounding_check(draft: str, index_path: str, cfg_r: dict,
                    resume_text: str = "") -> tuple[int, int, list[str], list[str]]:
    """Check every drafted bullet against the resume index.

    Returns (supported, total, unsupported_bullets, kept_bullets).
    A bullet is supported when its strongest span clears the similarity floor
    AND it introduces no numbers absent from the resume.
    """
    bullets = [b.strip(" -*\t") for b in draft.splitlines() if len(b.split()) >= 4]
    store, _ = rt.open_store(index_path, cfg_r.get("backend", "chroma"))
    floor = cfg_r.get("min_sim", 0.25)
    supported, unsupported, kept = 0, [], []
    for b in bullets:
        best = 0.0
        for span in _spans(b):
            hits = store.query(span, k=cfg_r.get("k", 4))
            best = max(best, max((h["sim"] for h in hits), default=0.0))
        bad_nums = invented_numbers(b, resume_text) if resume_text else []
        if bad_nums:
            unsupported.append(f"invented figure {bad_nums[0]}: {b[:70]}")
        elif best >= floor:
            supported += 1
            kept.append(b)
        else:
            # Report how close it came. A bullet at 0.24 against a floor of
            # 0.25 is a threshold that needs calibrating; one at 0.05 is a
            # claim the resume genuinely does not support. Without the number
            # those two look identical, and they need opposite responses.
            unsupported.append(f"{b[:80]} [best match {best:.2f} < floor {floor}]")
    return supported, len(bullets), unsupported, kept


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

def _call_any(models, prompt: str, max_tokens: int = 700, log=None) -> str | None:
    """Try each model in turn and return the first real answer.

    Free-tier model availability is not stable: a model that worked last week
    can be withdrawn, and the call then fails in a way that looks exactly like
    a strict check rejecting the work. A named list means one withdrawal
    degrades the run instead of silently disabling a whole agent.
    """
    if isinstance(models, str):
        models = [models]
    for i, m in enumerate(models):
        if not m:
            continue
        out = _call(m, prompt, max_tokens)
        if out:
            if i and log:
                log(f"  [tot] fell back to {m} for this call")
            return out
    return None


def critic_vote(posting, branches: list[Branch], model, log=None) -> int | None:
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
    out = _call_any(model, prompt, max_tokens=120, log=log)
    if not out:
        return None
    m = re.search(r"\d+", out)
    if not m:
        return None
    idx = int(m.group()) - 1
    return idx if 0 <= idx < len(branches) else None


# ------------------------------------------------------------- the BFS loop

def tailor(posting, evidence: list[dict], cfg: dict, log=print,
           generator=None, resume_text: str = "") -> tuple[Branch | None, list[Branch]]:
    """Run the tree for one posting. Returns (winner, all_branches).

    `generator` lets tests inject deterministic strategies/drafts instead of
    calling a model.
    """
    tcfg = cfg.get("tot", {})
    b_limit = tcfg.get("breadth", 3)
    max_words = tcfg.get("max_words", 200)
    min_cov = tcfg.get("min_coverage", 0.5)
    repair = tcfg.get("repair", True)
    min_bullets = tcfg.get("min_bullets", 3)
    min_grounded = tcfg.get("min_grounded_ratio", 0.6)
    gen_model = cfg["models"].get("tailor", cfg["models"]["rationale"])
    critic_model = cfg["models"].get("critic", gen_model)
    index_path = cfg["retrieval"]["index_path"]

    # ---- level 1: strategies (one call)
    if generator:
        strategies = generator.strategies(posting, evidence, b_limit)
    else:
        strategies = propose_strategies(posting, evidence, gen_model, b_limit, log=log)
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
        if draft:
            truncated = last_call_truncated() and not generator
            draft = clean_draft(draft)
            if truncated:
                lines = draft.splitlines()
                if len(lines) > 1:
                    draft = "\n".join(lines[:-1])
                    log(f"  [tot] {br.id} was cut off by the token limit - "
                        "dropped the unfinished last bullet")
                else:
                    draft = ""
                    log(f"  [tot] {br.id} was cut off with nothing complete to keep")
        if not draft:
            # An empty draft is a failed call, not a rejected idea. Say which,
            # so a rate limit is never mistaken for a strict rubric.
            why = last_call_failure() if not generator else None
            br.status, br.cut_reason = "pruned", "no draft returned"
            if why:
                log(f"  [tot] {br.id} produced nothing - {why}")
            branches.append(br)
            continue
        br.draft = draft
        br.words = len(draft.split())

        sup, total, unsup, kept = grounding_check(draft, index_path, cfg["retrieval"],
                                                  resume_text)
        br.supported_claims, br.total_claims, br.unsupported = sup, total, unsup

        # A draft where most bullets fail is not a repairable draft, it is a
        # bad one. Checking the ratio here keeps the decision deterministic:
        # the critic never gets the chance to prefer a long weak draft over a
        # short solid one, which is exactly the failure this design guards.
        ratio = (sup / total) if total else 0.0
        if ratio < min_grounded:
            br.status = "pruned"
            br.cut_reason = f"only {sup}/{total} bullets grounded ({ratio:.0%})"
            log(f"  [tot] {br.id} PRUNED - {br.cut_reason}")
            for u in unsup[:3]:
                log(f"         unsupported: {u}")
            branches.append(br)
            continue

        # Repair before pruning. An unsupported bullet is a bad bullet, not
        # necessarily a bad strategy, so the bullet is removed and the branch
        # continues if enough of it survives. Killing whole branches on one bad
        # line is how a truthful agent ends up producing nothing at all.
        if unsup and repair and len(kept) >= min_bullets:
            br.removed = len(unsup)
            br.draft = "\n".join(f"- {k.lstrip('- ')}" for k in kept)
            draft = br.draft
            br.words = len(draft.split())
            log(f"  [tot] {br.id} repaired - dropped {br.removed} unsupported "
                f"bullet(s), {len(kept)} kept")
            unsup = []

        hit, tot_reqs = coverage_check(draft, evidence)
        br.requirements_hit, br.requirements_total = hit, tot_reqs
        br.coverage = (hit / tot_reqs) if tot_reqs else 0.0

        if unsup:
            br.status = "pruned"
            br.cut_reason = (f"unsupported claim: \"{unsup[0][:60]}\""
                             if len(kept) < min_bullets
                             else f"too little left after repair ({len(kept)} bullets)")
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
        # If nothing was written at all, the cause is the API, not the rubric.
        if all(b.cut_reason == "no draft returned" for b in branches):
            why = last_call_failure()
            log("  [tot] no branch produced any text, so this is a model or API "
                "failure rather than a strict check.")
            if why:
                log(f"  [tot] last failure: {why}")
            log("  [tot] to keep working offline, run with JOBPILOT_MOCK=1")
        return None, branches

    # ---- selection
    if len(survivors) > 1:
        pick = (generator.vote(survivors) if generator
                else critic_vote(posting, survivors, critic_model, log=log))
        if pick is None:
            why = last_call_failure() if not generator else None
            log("  [tot] critic unavailable - falling back to coverage, then length"
                + (f" ({why})" if why else ""))
            survivors.sort(key=lambda x: (-x.coverage, x.words))
            pick = 0
        else:
            log(f"  [tot] critic voted for {survivors[pick].id}")

        # The critic may choose between drafts, but not against the checks.
        # Coverage and groundedness are measured, not judged, so a draft that
        # is worse on both and better on neither cannot be the winner however
        # persuasive it reads. This is the same rule as everywhere else: a
        # model decides only what code cannot.
        chosen = survivors[pick]
        better = [s for s in survivors
                  if s is not chosen
                  and s.coverage >= chosen.coverage
                  and s.grounded_ratio() >= chosen.grounded_ratio()
                  and (s.coverage > chosen.coverage
                       or s.grounded_ratio() > chosen.grounded_ratio())]
        if better:
            best = max(better, key=lambda s: (s.coverage, s.grounded_ratio(), -s.words))
            log(f"  [tot] overriding the vote: {best.id} covers "
                f"{best.requirements_hit}/{best.requirements_total} and {chosen.id} "
                f"covers {chosen.requirements_hit}/{chosen.requirements_total}, "
                f"and neither is better grounded")
            pick = survivors.index(best)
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
