"""Run the whole pipeline over the fixed posting set and report the metrics.

Checkpoint 6.1 defined seven measures. This script produces six of them from
an actual run; the seventh (how often I keep the draft the Reviewer picked)
needs a human and is reported as such rather than invented.

    PYTHONPATH=src python scripts/evaluate.py            # offline, deterministic
    PYTHONPATH=src python scripts/evaluate.py --llm      # real model calls

Offline the drafts come from the deterministic generator, so the numbers are
reproducible and a change in them means a change in the system. With --llm the
same measures run against the real models and OPENROUTER_API_KEY must be set.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobpilot import memory as mem          # noqa: E402
from jobpilot import retrieval as rt        # noqa: E402
from jobpilot import score as sc            # noqa: E402
from jobpilot import search as sm           # noqa: E402
from jobpilot import tot as tt              # noqa: E402
from jobpilot.cli import _MockGenerator     # noqa: E402


def load():
    """Always the synthetic persona, and its own index.

    Published metrics have to be reproducible by someone else, so this never
    reads a private resume even when one is present - and it uses the public
    index, so the numbers cannot be computed against a different document.
    """
    os.environ["JOBPILOT_PUBLIC_PROFILE"] = "1"
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    prefs = yaml.safe_load((ROOT / cfg["paths"]["preferences"]).read_text())
    resume = (ROOT / cfg["paths"]["master_resume"]).read_text()
    rcfg = dict(cfg["retrieval"], index_path=str(ROOT / cfg["retrieval"]["index_path"]))
    return dict(cfg, retrieval=rcfg), prefs, resume


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="use real models instead of the offline generator")
    args = ap.parse_args()

    cfg, prefs, resume = load()
    index_path = cfg["retrieval"]["index_path"]
    if not Path(index_path).exists():
        rt.build_index(resume, index_path, prefer=cfg["retrieval"]["backend"])
    _, backend = rt.open_store(index_path, cfg["retrieval"]["backend"])
    gen = None if args.llm else _MockGenerator(resume)

    # Expand every branch, so pruning and repair are actually measured.
    cfg = dict(cfg, tot=dict(cfg["tot"], early_stop=False))

    postings = sm.search_cache(str(ROOT / cfg["paths"]["cache"]), prefs)
    unique, exact_dups = sm.dedupe(postings, set())
    unique, merges = rt.collapse_near_duplicates(
        unique, thresholds=cfg.get("dedupe", {}).get("thresholds"),
        index_path=index_path, prefer=cfg["retrieval"]["backend"])

    totals = dict(bullets=0, grounded=0, reqs=0, supported=0, covered=0,
                  branches=0, pruned=0, repaired=0, invented=0, calls=0, packages=0)
    rows, started = [], time.time()

    for p in unique:
        ev = rt.evidence_for_jd(p.description, index_path, k=cfg["retrieval"]["k"],
                                min_sim=cfg["retrieval"]["min_sim"],
                                prefer=cfg["retrieval"]["backend"])
        supported = sum(1 for r in ev if r["evidence"])
        totals["reqs"] += len(ev)
        totals["supported"] += supported
        if not supported:
            rows.append((f"{p.title} - {p.company}", "no evidence", "-", "-", "-"))
            continue

        winner, branches = tt.tailor(p, ev, cfg, generator=gen, resume_text=resume)
        totals["branches"] += len(branches)
        totals["pruned"] += sum(1 for b in branches if b.status == "pruned")
        totals["repaired"] += sum(1 for b in branches if b.removed)
        # One call to propose strategies, one per draft, one vote.
        totals["calls"] += 0 if gen else 1 + len(branches) + (1 if winner else 0)

        if not winner:
            rows.append((f"{p.title} - {p.company}", "all branches pruned",
                         f"0/{supported}", f"{len(branches)} branches", "-"))
            continue

        sup, total, unsup, _ = tt.grounding_check(winner.draft, index_path,
                                                  cfg["retrieval"], resume)
        hit, tot_reqs = tt.coverage_check(winner.draft, ev)
        invented = tt.invented_numbers(winner.draft, resume)
        totals["bullets"] += total
        totals["grounded"] += sup
        totals["covered"] += hit
        totals["invented"] += len(invented)
        totals["packages"] += 1
        rows.append((f"{p.title} - {p.company}", winner.strategy[:52],
                     f"{hit}/{tot_reqs}", f"{sup}/{total}", str(len(invented))))

    elapsed = time.time() - started
    b = totals

    print("\n=== JobPilot evaluation ===")
    print(f"  generator: {'live models' if args.llm else 'deterministic offline'}"
          f" | retrieval backend: {backend}")
    print(f"  postings: {len(postings)} cached, {len(exact_dups)} exact duplicate(s) removed, "
          f"{len(merges)} near-duplicate pair(s) merged, {len(unique)} scored\n")

    print(f"  {'posting':46} {'strategy':54} {'cover':>7} {'grounded':>9} {'invented':>9}")
    for r in rows:
        print(f"  {r[0][:46]:46} {r[1][:54]:54} {r[2]:>7} {r[3]:>9} {r[4]:>9}")

    pct = lambda n, d: f"{n}/{d} ({n / d:.0%})" if d else "n/a"
    print("\n  --- metrics ---")
    print(f"  Groundedness           {pct(b['grounded'], b['bullets'])} bullets traceable to the resume")
    print(f"  Invented figures       {b['invented']} (exact match against the resume)")
    print(f"  Requirement coverage   {pct(b['covered'], b['supported'])} of requirements with evidence")
    print(f"  Prune rate             {pct(b['pruned'], b['branches'])} of branches removed by the Verifier")
    print(f"  Repair rate            {pct(b['repaired'], b['branches'])} of branches lost bullets but survived")
    print(f"  Packages prepared      {b['packages']} (submitted: 0 - there is no submit path)")
    print(f"  Cost                   {b['calls']} model calls"
          f"{' (offline run spends none)' if not args.llm else ''}, {elapsed:.2f}s total")
    print("  Agreement with me      needs a human; not measurable in an automated run\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
