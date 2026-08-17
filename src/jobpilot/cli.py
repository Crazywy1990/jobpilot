"""JobPilot CLI - Module 3: search -> dedupe -> retrieval-grounded scoring.

Usage:
    python -m jobpilot.cli index              # build/rebuild the resume vector index
    python -m jobpilot.cli run                # offline demo (cached postings), RAG on
    python -m jobpilot.cli run --no-rag       # same run with retrieval OFF (comparison)
    python -m jobpilot.cli run --live         # live sources with fallback ladder
    python -m jobpilot.cli run --live --llm   # + LLM rationales grounded in evidence
    python -m jobpilot.cli evidence 2         # show retrieval detail for shortlist item N
"""
import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from . import memory as mem
from . import normalize as nz
from . import retrieval as rt
from . import tot as tt
from . import score as sc
from . import search as sm

ROOT = Path(__file__).resolve().parents[2]


def _open_memory(cfg):
    return mem.Memory(str(ROOT / cfg["paths"]["memory_db"]))


def _cfg():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    prefs = yaml.safe_load((ROOT / cfg["paths"]["preferences"]).read_text())
    resume = (ROOT / cfg["paths"]["master_resume"]).read_text()
    return cfg, prefs, resume


def cmd_index(normalize: bool) -> int:
    cfg, _, resume = _cfg()
    path = str(ROOT / cfg["retrieval"]["index_path"])
    if normalize:
        resume, rep = nz.normalize_resume(resume)
        print(f"\n  [normalize] split {rep['bullets_split']} compound bullet(s); "
              f"{rep['compound_but_unsplit']} looked compound but could not be split safely")
    n, backend = rt.build_index(resume, path, prefer=cfg["retrieval"]["backend"])
    print(f"\nIndexed {n} resume chunks into {backend} at {path}")

    health = nz.index_health(rt.chunk_resume(resume))
    print(f"\n  Index health: {health['chunks']} chunks, median {health['median_words']} "
          f"words, longest {health['longest']}, {health['compound_chunks']} compound "
          f"({health['compound_pct']:.0%})")
    if health["healthy"]:
        print("  Index looks healthy - coverage scores should be meaningful.\n")
    else:
        for w in health["warnings"]:
            print(f"  WARNING: {w}")
        print("  Fix the resume or run 'index --normalize' before trusting scores.\n")
    return 0


def _load_postings(cfg, prefs, live):
    cache = str(ROOT / cfg["paths"]["cache"])
    if live:
        return sm.search_with_fallback(prefs, cfg, cache)
    postings = sm.search_cache(cache, prefs)
    print(f"  [offline] {len(postings)} cached postings loaded")
    return postings, False


def cmd_run(live: bool, llm: bool, no_rag: bool) -> int:
    cfg, prefs, resume = _cfg()
    print("\n=== JobPilot run ===")
    postings, fresh = _load_postings(cfg, prefs, live)

    memory = _open_memory(cfg)
    new, dup = sm.dedupe(postings, memory.seen_keys())
    print(f"  {len(new)} new after exact dedupe ({len(dup)} already seen/duplicate)")

    ddcfg = cfg.get("dedupe", {})
    if ddcfg.get("semantic", True) and len(new) > 1:
        kept, merges = rt.collapse_near_duplicates(
            new, thresholds=ddcfg.get("thresholds"),
            index_path=str(ROOT / cfg["retrieval"]["index_path"]),
            prefer=cfg["retrieval"]["backend"])
        for m in merges:
            print(f"  [dedupe] merged {len(m['merged'])} near-duplicate(s) into "
                  f"\"{m['kept']}\" (sim {m['similarity']}, {m['backend']})")
            for x in m["merged"]:
                print(f"           - {x}")
        if merges:
            print(f"  {len(kept)} postings after semantic collapse")
        new = kept
    memory.record_seen(new)
    if not fresh:
        print("  NOTE: results are from CACHE and may be STALE")

    rcfg = cfg.get("retrieval", {})
    rag = None
    if rcfg.get("enabled") and not no_rag:
        index_dir = ROOT / rcfg["index_path"]
        if not index_dir.exists():
            print("  [rag] no index found - building it now")
            rt.build_index(resume, str(index_dir), prefer=rcfg["backend"])
        _, backend = rt.open_store(str(index_dir), rcfg["backend"])
        print(f"  [rag] retrieval ON (backend={backend}, k={rcfg['k']}, "
              f"min_sim={rcfg['min_sim']})")
        rag = {"index_path": str(index_dir), "k": rcfg["k"],
               "min_sim": rcfg["min_sim"], "backend": rcfg["backend"]}
    else:
        print("  [rag] retrieval OFF - keyword overlap scoring")

    model = cfg.get("models", {}).get("rationale") if llm else None
    ranked = sc.rank(new, prefs, resume, llm_model=model,
                     llm_top_n=cfg.get("models", {}).get("rationale_top_n", 3),
                     rag=rag)

    bias = memory.learned_bias()
    if bias:
        print(f"  [memory] learned preferences applied: "
              + ", ".join(f"{k}{v:+.2f}" for k, v in sorted(bias.items())
                          if not k.startswith("company:")))
        for p, fs in ranked:
            adj = 0.0
            for attr in mem.Memory._attributes(p):
                if attr in bias:
                    adj += 5 * bias[attr]          # +/-5 points per learned attribute
            if adj:
                fs.score = round(max(0.0, min(100.0, fs.score + adj)), 1)
                fs.rationale += f" | memory adj {adj:+.1f}"
        ranked.sort(key=lambda t: t[1].score, reverse=True)

    print(f"\n  Ranked shortlist ({len(ranked)} postings):\n")
    for i, (p, fs) in enumerate(ranked, 1):
        flag_s = f"  !! {', '.join(fs.flags)}" if fs.flags else ""
        print(f"  {i}. [{fs.score:5.1f}] {p.title} - {p.company} ({p.location}){flag_s}")
        print(f"       {fs.rationale}")
        if getattr(p, "duplicates", None):
            print(f"       also posted as: " +
                  "; ".join(f"{d['title']} - {d['company']}" for d in p.duplicates))
        if p.url:
            print(f"       {p.url}")
        print()
    print("  Flagged postings need your decision; nothing proceeds without it.")
    print("  Next (Module 4): Tree-of-Thought tailoring for approved postings.\n")
    return 0


def cmd_evidence(n: int) -> int:
    """Show the retrieval detail behind one posting's score."""
    cfg, prefs, resume = _cfg()
    postings = sm.search_cache(str(ROOT / cfg["paths"]["cache"]), prefs)
    if not 1 <= n <= len(postings):
        print(f"pick 1..{len(postings)}")
        return 1
    p = postings[n - 1]
    rcfg = cfg["retrieval"]
    recs = rt.evidence_for_jd(p.description, str(ROOT / rcfg["index_path"]),
                              k=rcfg["k"], min_sim=rcfg["min_sim"],
                              prefer=rcfg["backend"])
    print(f"\n=== Retrieval detail: {p.title} - {p.company} ===\n")
    for r in recs:
        print(f"  REQUIREMENT: {r['requirement'][:110]}")
        if r["evidence"]:
            for h in r["evidence"][:2]:
                print(f"     -> [{h['sim']:.3f}] ({h['section']}) {h['text'][:90]}")
        else:
            print("     -> NO SUPPORTING EVIDENCE (counted as a gap)")
        print()
    return 0


def cmd_decide(n: int, decision: str, reason: str) -> int:
    """Record the user's approve/reject on a cached posting (Module 6 will move
    this into the review UI). Every decision teaches the preference profile."""
    cfg, prefs, resume = _cfg()
    postings = sm.search_cache(str(ROOT / cfg["paths"]["cache"]), prefs)
    if not 1 <= n <= len(postings):
        print(f"pick 1..{len(postings)}")
        return 1
    p = postings[n - 1]
    memory = _open_memory(cfg)
    memory.record_decision(p, decision, reason)
    print(f"\n  recorded: {decision} - {p.title} at {p.company}"
          + (f" ({reason})" if reason else ""))
    b = memory.learned_bias()
    print(f"  learned preferences now: {b or 'not enough evidence yet'}\n")
    return 0


def cmd_memory() -> int:
    cfg, _, _ = _cfg()
    memory = _open_memory(cfg)
    print("\n=== Long-term memory (SQLite) ===")
    for k, v in memory.stats().items():
        print(f"  {k:22} {v}")
    b = memory.learned_bias()
    print(f"  {'learned_bias':22} {b or 'not enough evidence yet'}\n")
    return 0


def cmd_tailor(n: int, no_tot: bool, no_early_stop: bool) -> int:
    """Run Tree-of-Thought tailoring for one posting from the cached shortlist."""
    cfg, prefs, resume = _cfg()
    postings = sm.search_cache(str(ROOT / cfg["paths"]["cache"]), prefs)
    if not 1 <= n <= len(postings):
        print(f"pick 1..{len(postings)}")
        return 1
    p = postings[n - 1]
    rcfg = cfg["retrieval"]
    index_dir = ROOT / rcfg["index_path"]
    if not index_dir.exists():
        rt.build_index(resume, str(index_dir), prefer=rcfg["backend"])
    rcfg = dict(rcfg, index_path=str(index_dir))
    cfg = dict(cfg, retrieval=rcfg)

    evidence = rt.evidence_for_jd(p.description, str(index_dir), k=rcfg["k"],
                                  min_sim=rcfg["min_sim"], prefer=rcfg["backend"])
    supported = sum(1 for r in evidence if r["evidence"])
    print(f"\n=== Tailoring: {p.title} - {p.company} ===")
    print(f"  {supported}/{len(evidence)} requirements have resume evidence")

    gen = _MockGenerator(resume) if os.getenv("JOBPILOT_MOCK") else None
    if gen:
        print("  [mock] JOBPILOT_MOCK set - using deterministic offline generator")

    if no_tot:
        print("  [baseline] single draft, no branching")
        strat = "Lead with the most relevant supported experience."
        draft = (gen.draft(p, evidence, strat, cfg["tot"]["max_words"]) if gen
                 else tt.write_draft(p, evidence, strat,
                                     cfg["models"].get("tailor"), cfg["tot"]["max_words"]))
        if not draft:
            print("  no draft produced (is OPENROUTER_API_KEY set?)\n")
            return 1
        sup, total, unsup = tt.grounding_check(draft, str(index_dir), rcfg)
        hit, tot_reqs = tt.coverage_check(draft, evidence)
        print(f"\n{draft}\n")
        print(f"  grounded claims {sup}/{total}, coverage {hit}/{tot_reqs}"
              + (f", UNSUPPORTED: {unsup[0][:60]}" if unsup else ""))
        print("  Note: with no branching this draft is accepted or rejected as-is.\n")
        return 0

    if no_early_stop:
        cfg = dict(cfg, tot=dict(cfg["tot"], early_stop=False))
    winner, branches = tt.tailor(p, evidence, cfg, generator=gen)
    memory = _open_memory(cfg)
    memory.record_branches(p, branches)

    print("\n  Branch summary:")
    for b in branches:
        r = b.to_row()
        mark = {"winner": "WINNER", "ranked": "kept  ", "pruned": "pruned"}.get(r["status"], r["status"])
        print(f"    {r['id']}  {mark}  coverage {r['requirements']}  "
              f"claims {r['claims']}  {r['words']}w"
              + (f"  <- {r['cut_reason']}" if r["cut_reason"] else ""))
    if winner:
        print(f"\n  Selected strategy: {winner.strategy}\n")
        print(winner.draft)
        print("\n  Nothing is submitted. Approve or reject this package yourself.\n")
    else:
        print("\n  No draft survived the checks. Nothing to review.\n")
    return 0


class _MockGenerator:
    """Deterministic stand-in for the LM, so the tree logic can be tested offline.

    Strategy 1 stays inside the evidence (should survive).
    Strategy 2 is deliberately thin (should fail the coverage check).
    Strategy 3 invents a tool (should fail the grounding gate).
    """

    def __init__(self, resume: str):
        self.resume = resume

    def strategies(self, posting, evidence, b):
        return [
            "Lead with the strongest supported evidence and mirror the posting's language.",
            "Lead with a short summary and keep detail to a minimum.",
            "Lead with tooling breadth, including platforms not in the resume.",
        ][:b]

    def draft(self, posting, evidence, strategy, max_words):
        sup = [r["evidence"][0]["text"] for r in evidence if r["evidence"]]
        if "minimum" in strategy:
            return "- " + (sup[0] if sup else "Analytics experience across teams.")
        if "not in the resume" in strategy:
            body = ["- Administered Collibra data catalog and tuned Snowflake warehouses."]
            body += [f"- {t}" for t in sup[:2]]
            return "\n".join(body)
        return "\n".join(f"- {t}" for t in sup[:5]) or "- Analytics experience."

    def vote(self, survivors):
        return 0


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(prog="jobpilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ip = sub.add_parser("index", help="build the resume vector index")
    ip.add_argument("--normalize", action="store_true",
                    help="split compound bullets before indexing")
    rp = sub.add_parser("run", help="search, dedupe, score, rank")
    rp.add_argument("--live", action="store_true")
    rp.add_argument("--llm", action="store_true")
    rp.add_argument("--no-rag", action="store_true", help="disable retrieval (comparison)")
    ep = sub.add_parser("evidence", help="show retrieval detail for a cached posting")
    ep.add_argument("n", type=int)
    dp = sub.add_parser("decide", help="record approve/reject on a cached posting")
    dp.add_argument("n", type=int)
    dp.add_argument("decision", choices=["approved", "rejected"])
    dp.add_argument("--reason", default="")
    sub.add_parser("memory", help="show long-term memory stats")
    tp = sub.add_parser("tailor", help="Tree-of-Thought tailoring for one posting")
    tp.add_argument("n", type=int)
    tp.add_argument("--no-tot", action="store_true", help="single draft baseline")
    tp.add_argument("--no-early-stop", action="store_true",
                    help="expand every branch even if the first draft passes")
    a = ap.parse_args()
    if a.cmd == "index":
        return cmd_index(a.normalize)
    if a.cmd == "run":
        return cmd_run(a.live, a.llm, a.no_rag)
    if a.cmd == "evidence":
        return cmd_evidence(a.n)
    if a.cmd == "decide":
        return cmd_decide(a.n, a.decision, a.reason)
    if a.cmd == "memory":
        return cmd_memory()
    if a.cmd == "tailor":
        return cmd_tailor(a.n, a.no_tot, a.no_early_stop)
    return 1


if __name__ == "__main__":
    sys.exit(main())
