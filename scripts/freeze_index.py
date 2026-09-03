"""Record ChromaDB's retrieval results so the public demo can replay them.

Why this exists: the free host the demo runs on has 512 MB of RAM, and loading
the sentence-transformer model there gets the process killed. Falling back to
the TF-IDF store would have worked, but it is a different similarity measure,
so the demo would have quietly disagreed with the numbers in the report.

The demo is a fixed resume and a fixed set of cached postings scored by a
deterministic generator, so every text that will ever be embedded is known
ahead of time. This script embeds them here - on a machine that has the model -
and records what ChromaDB returned. The demo replays the recording. No
similarity maths is reimplemented, so replay cannot drift.

Run it on a machine where ChromaDB works, then commit the result:

    PYTHONPATH=src python scripts/freeze_index.py

It refuses to write anything unless the replay reproduces the ChromaDB run
exactly, so a bad recording fails here rather than on the demo.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobpilot import retrieval as rt        # noqa: E402
from jobpilot import search as sm           # noqa: E402
from jobpilot import tot as tt              # noqa: E402
from jobpilot.cli import _MockGenerator     # noqa: E402


def load():
    """The synthetic persona and its public index, never a private resume."""
    os.environ["JOBPILOT_PUBLIC_PROFILE"] = "1"
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    prefs = yaml.safe_load((ROOT / cfg["paths"]["preferences"]).read_text())
    resume = (ROOT / cfg["paths"]["master_resume"]).read_text()
    rcfg = dict(cfg["retrieval"], index_path=str(ROOT / cfg["retrieval"]["index_path"]))
    return dict(cfg, retrieval=rcfg), prefs, resume


def exercise(cfg, prefs, resume, index_path):
    """Touch every path that embeds anything, so nothing is missing later."""
    postings = sm.search_cache(str(ROOT / cfg["paths"]["cache"]), prefs)
    unique, _ = sm.dedupe(postings, set())
    rt.collapse_near_duplicates(
        unique, thresholds=cfg.get("dedupe", {}).get("thresholds"),
        index_path=index_path, prefer=cfg["retrieval"]["backend"])

    gen = _MockGenerator(resume)
    # Every posting, not only the survivors, and both early-stop settings:
    # the web app runs with early stop on, the evaluation with it off, and
    # they expand different numbers of branches.
    for early_stop in (False, True):
        run_cfg = dict(cfg, tot=dict(cfg["tot"], early_stop=early_stop))
        for p in postings:
            ev = rt.evidence_for_jd(p.description, index_path,
                                    k=cfg["retrieval"]["k"],
                                    min_sim=cfg["retrieval"]["min_sim"],
                                    prefer=cfg["retrieval"]["backend"])
            if not any(r["evidence"] for r in ev):
                continue
            winner, _ = tt.tailor(p, ev, run_cfg, generator=gen, resume_text=resume)
            if winner:
                tt.grounding_check(winner.draft, index_path,
                                   cfg["retrieval"], resume)


def normalize(text: str) -> str:
    """Drop the two lines that legitimately differ between the runs: the
    backend's name, and how long it took."""
    out = []
    for line in text.splitlines():
        if "retrieval backend:" in line or line.strip().startswith("Cost"):
            continue
        out.append(line.rstrip())
    return "\n".join(out)


def evaluate_output(frozen: bool) -> str:
    """Run the published evaluation in a cold process and capture its output."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    env.pop("JOBPILOT_FROZEN", None)
    if frozen:
        env["JOBPILOT_FROZEN"] = "1"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py")],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    if r.returncode != 0:
        sys.exit(f"evaluate.py failed:\n{r.stderr}")
    return r.stdout


def main() -> int:
    cfg, prefs, resume = load()
    index_path = cfg["retrieval"]["index_path"]

    n, backend = rt.build_index(resume, index_path,
                                prefer=cfg["retrieval"]["backend"])
    if backend != "chromadb":
        sys.exit(f"needs a working ChromaDB to record from, got {backend}. "
                 "Run this where the embedding model loads.")
    print(f"  indexed {n} chunks with {backend}")

    before = evaluate_output(frozen=False)

    rt._RECORDER = {"queries": {}, "vectors": {}}
    exercise(cfg, prefs, resume, index_path)
    recorded = rt._RECORDER
    rt._RECORDER = None
    print(f"  recorded {len(recorded['queries'])} queries, "
          f"{len(recorded['vectors'])} posting vectors")

    out = rt.frozen_path(index_path)
    out.write_text(json.dumps({
        "note": "Recorded ChromaDB results, replayed by the demo. "
                "Rebuild with scripts/freeze_index.py.",
        "backend": backend,
        "chunks": rt.chunk_resume(resume),
        "queries": recorded["queries"],
        "vectors": recorded["vectors"],
    }))
    print(f"  wrote {out.relative_to(ROOT)} "
          f"({out.stat().st_size / 1024:.0f} KB)")

    after = evaluate_output(frozen=True)
    if "[frozen] MISS" in after:
        out.unlink()
        sys.exit("recording is incomplete - it did not cover every query:\n"
                 + "\n".join(l for l in after.splitlines() if "MISS" in l))
    if normalize(before) != normalize(after):
        out.unlink()
        sys.exit("REPLAY DID NOT MATCH - recording deleted.\n"
                 "--- with ChromaDB ---\n" + before +
                 "--- replayed ---\n" + after)

    print("  replay reproduces the ChromaDB evaluation exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
