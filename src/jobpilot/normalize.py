"""Resume normalization and index health (answers Checkpoint 3.1 feedback).

The problem: retrieval quality depends on how the resume is written. A bullet
carrying three accomplishments produces one blurred vector that matches no
single requirement well, so the candidate loses coverage for reasons of
formatting rather than experience.

Two mechanisms, both before any scoring happens:

  normalize_resume()  splits compound bullets into one accomplishment each.
                      It may split and rephrase, never ADD. Every produced
                      chunk is verified against the original text, and a split
                      that introduces new content terms is rejected.

  index_health()      reports chunk count, median words per chunk, and how many
                      chunks still carry multiple action verbs, so the agent can
                      warn that coverage numbers will be unreliable BEFORE it
                      scores anything.

Deterministic by design: no model is required, so normalization cannot
hallucinate experience into the source of truth.
"""
from __future__ import annotations

import re
import statistics

ACTION_VERBS = {
    "built", "build", "designed", "design", "led", "lead", "managed", "manage",
    "analyzed", "analyse", "analyzed", "created", "create", "developed", "develop",
    "automated", "automate", "migrated", "migrate", "partnered", "partner",
    "presented", "present", "delivered", "deliver", "implemented", "implement",
    "owned", "own", "reduced", "reduce", "improved", "improve", "consolidated",
    "recommended", "launched", "maintained", "published", "wrote", "trained",
}

SPLIT_RE = re.compile(r",\s+(?=and\s+)|;\s+|\.\s+(?=[A-Z])")

STOP = set("a an and are as at be by for from has in is it of on or the to with will "
           "used using across into that this their our my".split())


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z][a-zA-Z+#.]{2,}", text.lower())
            if w not in STOP}


def _verb_count(text: str) -> int:
    return sum(1 for w in re.findall(r"[a-z]+", text.lower()) if w in ACTION_VERBS)


def split_bullet(text: str) -> list[str]:
    """Split one bullet into atomic statements, keeping each verifiable."""
    parts = [p.strip(" ,;.") for p in SPLIT_RE.split(text) if p.strip()]
    parts = [re.sub(r"^and\s+", "", p, flags=re.I) for p in parts]
    parts = [p for p in parts if len(p.split()) >= 4]
    if len(parts) < 2:
        return [text]
    # never add: every produced part must be a subset of the original's terms
    src = _terms(text)
    if any(not _terms(p).issubset(src) for p in parts):
        return [text]
    return parts


def normalize_resume(text: str) -> tuple[str, dict]:
    """Return (normalized_markdown, report)."""
    out, split_count, rejected = [], 0, 0
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out.append(line)
            continue
        if stripped.startswith(("-", "*")):
            body = stripped.lstrip("-* ").strip()
            parts = split_bullet(body)
            if len(parts) > 1:
                split_count += 1
                out.extend(f"- {p}" for p in parts)
            else:
                if _verb_count(body) > 1 and len(body.split()) > 25:
                    rejected += 1        # looks compound but could not split safely
                out.append(line)
        else:
            out.append(line)
    report = {"bullets_split": split_count, "compound_but_unsplit": rejected}
    return "\n".join(out), report


def index_health(chunks: list[dict], warn_median: int = 30,
                 warn_compound_pct: float = 0.30, warn_longest: int = 60) -> dict:
    """Metrics that decide whether coverage scores can be trusted."""
    if not chunks:
        return {"chunks": 0, "healthy": False, "warnings": ["index is empty"]}
    lengths = [len(c["text"].split()) for c in chunks]
    compound = [c for c in chunks if _verb_count(c["text"]) > 1]
    pct_compound = len(compound) / len(chunks)
    median_len = statistics.median(lengths)
    warnings = []
    if median_len > warn_median:
        warnings.append(f"median chunk is {median_len:.0f} words (over {warn_median}); "
                        "requirements may match weakly")
    if pct_compound > warn_compound_pct:
        warnings.append(f"{pct_compound:.0%} of chunks carry more than one action verb; "
                        "coverage scores will be unreliable")
    # A median can look fine while one chunk is enormous. A very long chunk is
    # an average of too many ideas: it matches lots of requirements weakly and
    # can outrank the short, precise bullet that should have won. Name it, so
    # the offending part of the resume can be found and split.
    longest = max(chunks, key=lambda c: len(c["text"].split()))
    n_longest = len(longest["text"].split())
    if n_longest > warn_longest:
        where = longest.get("section") or "the resume"
        warnings.append(
            f"longest chunk is {n_longest} words (over {warn_longest}), in "
            f"\"{where}\": \"{longest['text'][:60].strip()}...\" - split it into "
            f"separate bullets, or it will match everything weakly")
    return {
        "chunks": len(chunks),
        "median_words": round(median_len, 1),
        "longest": max(lengths),
        "compound_chunks": len(compound),
        "compound_pct": round(pct_compound, 2),
        "healthy": not warnings,
        "warnings": warnings,
    }
