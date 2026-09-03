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
from . import package as pkg
from . import retrieval as rt
from . import tot as tt
from . import score as sc
from . import search as sm

ROOT = Path(__file__).resolve().parents[2]


def _open_memory(cfg):
    return mem.Memory(str(ROOT / cfg["paths"]["memory_db"]))


def profile_paths(cfg) -> tuple[Path, Path, bool]:
    """Where to read the resume and preferences from.

    `data/profile/private/` is gitignored. If a file exists there it wins, so
    a real resume can sit beside the synthetic one without any risk of being
    committed to a public repository. The synthetic persona stays the default,
    which is what makes the repo safe to publish.
    """
    resume = ROOT / cfg["paths"]["master_resume"]
    prefs = ROOT / cfg["paths"]["preferences"]
    if os.getenv("JOBPILOT_PUBLIC_PROFILE"):
        # Force the synthetic persona even when a private one exists. Published
        # evidence has to be reproducible by someone else, and must not carry
        # a real resume or real salary expectations into a public file.
        return resume, prefs, False
    private = ROOT / "data" / "profile" / "private"
    p_resume, p_prefs = private / resume.name, private / prefs.name
    using_private = p_resume.exists()
    return (p_resume if using_private else resume,
            p_prefs if p_prefs.exists() else prefs,
            using_private)


def index_for(cfg, private: bool) -> str:
    """Each profile gets its own index.

    One shared index directory makes it possible to score a resume against an
    index built from a different one - the numbers look ordinary and are
    against the wrong document. Keeping them apart means switching profiles
    can never silently reuse the wrong index.
    """
    path = cfg["retrieval"]["index_path"]
    return f"{path}-private" if private else path


def _cfg():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    resume_path, prefs_path, private = profile_paths(cfg)
    if private:
        print("  [profile] using your private resume from data/profile/private/ "
              "(gitignored, never committed)")
    cfg = dict(cfg, retrieval=dict(cfg["retrieval"],
                                   index_path=index_for(cfg, private)))
    prefs = yaml.safe_load(prefs_path.read_text())
    resume = resume_path.read_text()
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


def cmd_run(live: bool, llm: bool, no_rag: bool, include_seen: bool = False) -> int:
    cfg, prefs, resume = _cfg()
    print("\n=== JobPilot run ===")
    postings, fresh = _load_postings(cfg, prefs, live)

    memory = _open_memory(cfg)
    seen_before = memory.seen_keys()
    # A weekly run should not resurface postings already reviewed. A
    # comparison run should, or the second run scores an empty list and the
    # two shortlists cannot be compared at all.
    new, dup = sm.dedupe(postings, set() if include_seen else seen_before)
    if include_seen:
        print(f"  {len(new)} postings after exact dedupe ({len(dup)} exact duplicate(s) "
              f"removed); --include-seen: postings already reviewed are kept and marked")
    else:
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

    if not ranked:
        print("\n  Ranked shortlist (0 postings): every posting has already been "
              "reviewed.\n  This is memory working, not a failure. To score them "
              "again anyway:\n    ... cli run --include-seen\n")
        return 0

    print(f"\n  Ranked shortlist ({len(ranked)} postings):\n")
    for i, (p, fs) in enumerate(ranked, 1):
        flag_s = f"  !! {', '.join(fs.flags)}" if fs.flags else ""
        mark = "  (already reviewed)" if p.dedupe_key() in seen_before else ""
        print(f"  {i}. [{fs.score:5.1f}] {p.title} - {p.company} ({p.location}){flag_s}{mark}")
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


def cmd_decide_package(n: int, decision: str, reason: str) -> int:
    """Record what you actually did with a prepared package."""
    cfg, prefs, _ = _cfg()
    postings = sm.search_cache(str(ROOT / cfg["paths"]["cache"]), prefs)
    if not 1 <= n <= len(postings):
        print(f"pick 1..{len(postings)}")
        return 1
    p = postings[n - 1]
    memory = _open_memory(cfg)
    memory.record_decision(p, "approved" if decision == "approve" else "rejected", reason)
    memory.set_status(p.dedupe_key(), "submitted" if decision == "approve" else "declined")
    print(f"\n  recorded: {decision} - {p.title} at {p.company}"
          + (f" ({reason})" if reason else ""))
    print(f"  learned preferences now: {memory.learned_bias() or 'not enough evidence yet'}\n")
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


def cmd_tailor(n: int, no_tot: bool, no_early_stop: bool, docx: bool) -> int:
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
        sup, total, unsup, _ = tt.grounding_check(draft, str(index_dir), rcfg, resume)
        hit, tot_reqs = tt.coverage_check(draft, evidence)
        print(f"\n{draft}\n")
        print(f"  grounded claims {sup}/{total}, coverage {hit}/{tot_reqs}"
              + (f", UNSUPPORTED: {unsup[0][:60]}" if unsup else ""))
        print("  Note: with no branching this draft is accepted or rejected as-is.\n")
        return 0

    if no_early_stop:
        cfg = dict(cfg, tot=dict(cfg["tot"], early_stop=False))
    winner, branches = tt.tailor(p, evidence, cfg, generator=gen, resume_text=resume)
    memory = _open_memory(cfg)
    memory.record_branches(p, branches)

    print("\n  Branch summary:")
    for b in branches:
        r = b.to_row()
        mark = {"winner": "WINNER", "ranked": "kept  ", "pruned": "pruned"}.get(r["status"], r["status"])
        note = f"  <- {r['cut_reason']}" if r["cut_reason"] else (
            f"  (repaired: {r['removed']} bullet(s) dropped)" if r["removed"] else "")
        print(f"    {r['id']}  {mark}  coverage {r['requirements']}  "
              f"claims {r['claims']}  {r['words']}w{note}")
    if winner:
        print(f"\n  Selected strategy: {winner.strategy}\n")
        print(winner.draft)
        out_root = ROOT / cfg["paths"].get("applications", "applications")
        folder = pkg.write_package(p, winner, branches, evidence, resume, cfg,
                                   str(out_root))
        if docx:
            path = pkg.to_docx((folder / "resume_tailored.md").read_text(),
                               str(folder / "resume_tailored.docx"))
            print(f"\n  Word version: {Path(path).name}")
        rel = folder.relative_to(ROOT)
        memory.set_status(p.dedupe_key(), "prepared")
        print(f"\n  Package written to {rel}/")
        print(f"    resume_tailored.md  - the document, experience bullets tailored,")
        print(f"                          contact, skills and education copied as-is")
        print(f"    REVIEW.md           - strategy, branches, gaps, and a checklist")
        print("\n  Status: PREPARED, not submitted. Read it, then run:")
        print(f"    ... cli approve {n}     (you sent it)")
        print(f"    ... cli reject {n} --reason \"...\"   (you decided not to)\n")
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
    rp.add_argument("--include-seen", action="store_true",
                    help="score postings already reviewed too, marked as such "
                         "(needed to compare two runs over the same postings)")
    ep = sub.add_parser("evidence", help="show retrieval detail for a cached posting")
    ep.add_argument("n", type=int)
    dp = sub.add_parser("decide", help="record approve/reject on a cached posting")
    dp.add_argument("n", type=int)
    dp.add_argument("decision", choices=["approved", "rejected"])
    dp.add_argument("--reason", default="")
    sub.add_parser("memory", help="show long-term memory stats")
    ap_ = sub.add_parser("approve", help="record that you sent a prepared package")
    ap_.add_argument("n", type=int)
    ap_.add_argument("--reason", default="")
    rj = sub.add_parser("reject", help="record that you decided not to send it")
    rj.add_argument("n", type=int)
    rj.add_argument("--reason", default="")
    tp = sub.add_parser("tailor", help="Tree-of-Thought tailoring for one posting")
    tp.add_argument("n", type=int)
    tp.add_argument("--no-tot", action="store_true", help="single draft baseline")
    tp.add_argument("--no-early-stop", action="store_true",
                    help="expand every branch even if the first draft passes")
    tp.add_argument("--docx", action="store_true", help="also write a Word version")
    a = ap.parse_args()
    if a.cmd == "index":
        return cmd_index(a.normalize)
    if a.cmd == "run":
        return cmd_run(a.live, a.llm, a.no_rag, a.include_seen)
    if a.cmd == "evidence":
        return cmd_evidence(a.n)
    if a.cmd == "decide":
        return cmd_decide(a.n, a.decision, a.reason)
    if a.cmd == "memory":
        return cmd_memory()
    if a.cmd in ("approve", "reject"):
        return cmd_decide_package(a.n, a.cmd, a.reason)
    if a.cmd == "tailor":
        return cmd_tailor(a.n, a.no_tot, a.no_early_stop, a.docx)
    return 1


if __name__ == "__main__":
    sys.exit(main())
