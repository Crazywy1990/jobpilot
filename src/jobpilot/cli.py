"""JobPilot CLI - Module 2: search -> dedupe -> score -> ranked shortlist.

Usage:
    python -m jobpilot.cli run              # offline demo (cached postings)
    python -m jobpilot.cli run --live       # live sources with fallback ladder
    python -m jobpilot.cli run --live --llm # add LLM rationales (needs OPENROUTER_API_KEY)
"""
import argparse
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from . import search as sm
from . import score as sc

ROOT = Path(__file__).resolve().parents[2]


def cmd_run(live: bool, llm: bool) -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    prefs = yaml.safe_load((ROOT / cfg["paths"]["preferences"]).read_text())
    resume_text = (ROOT / cfg["paths"]["master_resume"]).read_text()
    cache = str(ROOT / cfg["paths"]["cache"])

    print("\n=== JobPilot run ===")
    if live:
        postings, fresh = sm.search_with_fallback(prefs, cfg, cache)
    else:
        postings, fresh = sm.search_cache(cache, prefs), False
        print(f"  [offline] {len(postings)} cached postings loaded")

    seen = sm.load_seen(str(ROOT / cfg["paths"]["seen_db"]))
    new, dup = sm.dedupe(postings, seen)
    print(f"  {len(new)} new after dedupe ({len(dup)} already seen/duplicate)")
    if not fresh:
        print("  NOTE: results are from CACHE and may be STALE")

    model = cfg.get("models", {}).get("rationale") if llm else None
    ranked = sc.rank(new, prefs, resume_text, llm_model=model,
                     llm_top_n=cfg.get("models", {}).get("rationale_top_n", 3))

    print(f"\n  Ranked shortlist ({len(ranked)} postings):\n")
    for i, (p, fs) in enumerate(ranked, 1):
        flag_s = f"  !! {', '.join(fs.flags)}" if fs.flags else ""
        print(f"  {i}. [{fs.score:5.1f}] {p.title} - {p.company} ({p.location}){flag_s}")
        print(f"       {fs.rationale}")
        if p.url:
            print(f"       {p.url}")
        print()
    print("  Flagged postings need your decision; nothing proceeds without it.")
    print("  Next (Module 3): retrieval-grounded resume tailoring for approved postings.\n")
    return 0


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(prog="jobpilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run", help="search, dedupe, score, rank")
    rp.add_argument("--live", action="store_true")
    rp.add_argument("--llm", action="store_true", help="LLM rationales for top postings")
    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args.live, args.llm)
    return 1


if __name__ == "__main__":
    sys.exit(main())
