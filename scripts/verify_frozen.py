"""Check the demo image will replay ChromaDB rather than quietly fall back.

Run during the Docker build, where a failure stops the image being shipped:

    JOBPILOT_FROZEN=1 PYTHONPATH=src python scripts/verify_frozen.py

The recording is only useful if it covers every query the demo can make. A
missing one is not an error at runtime - it falls through to the TF-IDF store
and still answers - which is exactly why it needs catching here instead.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ["JOBPILOT_FROZEN"] = "1"
os.environ["JOBPILOT_PUBLIC_PROFILE"] = "1"

from jobpilot import retrieval as rt        # noqa: E402
from jobpilot import search as sm           # noqa: E402


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    index_path = str(ROOT / cfg["retrieval"]["index_path"])
    k = cfg["retrieval"]["k"]

    store, backend = rt.open_store(index_path, cfg["retrieval"]["backend"])
    if backend != "chromadb (precomputed)":
        sys.exit(f"expected the recording to be used, got {backend!r}. "
                 f"Is {rt.frozen_path(index_path).name} present?")

    prefs = yaml.safe_load((ROOT / cfg["paths"]["preferences"]).read_text())
    postings = sm.search_cache(str(ROOT / cfg["paths"]["cache"]), prefs)
    if not postings:
        sys.exit("no cached postings to check against")

    missing = [req for p in postings for req in rt.chunk_jd(p.description)
               if rt.FrozenStore.key(req, k) not in store.queries]
    if missing:
        sys.exit(f"{len(missing)} requirement(s) not in the recording, e.g.:\n  "
                 + "\n  ".join(repr(m[:70]) for m in missing[:3])
                 + "\nRe-run scripts/freeze_index.py where ChromaDB works.")

    print(f"  frozen retrieval OK: {len(store.queries)} queries recorded, "
          f"every requirement in {len(postings)} cached postings covered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
