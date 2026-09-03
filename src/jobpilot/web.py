"""JobPilot web UI - the review step, out of the terminal.

The pipeline is unchanged. This module calls the same functions the CLI
calls (search, retrieval, scoring, Tree-of-Thought tailoring, packaging,
memory) and returns structured records instead of printing them, so there
is one implementation of the logic and two ways to look at it.

Two things stay true here that are true everywhere else in the project:
there is no submit endpoint, and "approve" records that the user sent the
application themselves.

Run locally:
    PYTHONPATH=src uvicorn jobpilot.web:app --reload

Without OPENROUTER_API_KEY the deterministic offline generator is used, so
a public deployment is reproducible and costs nothing.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from . import ingest as ing
from . import memory as mem
from . import normalize as nz
from . import package as pkg
from . import prefs as pf
from . import retrieval as rt
from . import score as sc
from . import search as sm
from . import tot as tt

ROOT = Path(__file__).resolve().parents[2]

# The CLI loads this at startup; the web app has to as well, or job board and
# model keys sitting in .env are invisible here and every run silently falls
# back to cached postings and the offline generator.
load_dotenv(ROOT / ".env")

app = FastAPI(title="JobPilot", docs_url="/api/docs")


# ------------------------------------------------------------------ helpers

def _cfg():
    from .cli import index_for, profile_paths
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    resume_path, prefs_path, private = profile_paths(cfg)
    prefs = yaml.safe_load(prefs_path.read_text())
    resume = resume_path.read_text()
    # Separate index per profile, so a private resume is never scored against
    # an index built from the synthetic one, or the reverse.
    rcfg = dict(cfg["retrieval"], index_path=str(ROOT / index_for(cfg, private)))
    return dict(cfg, retrieval=rcfg), prefs, resume


def _index(cfg, resume) -> str:
    path = cfg["retrieval"]["index_path"]
    if not Path(path).exists():
        rt.build_index(resume, path, prefer=cfg["retrieval"]["backend"])
    return path


def _generator(resume):
    """Offline generator unless a key is present, so the demo is free."""
    if os.getenv("OPENROUTER_API_KEY") and not os.getenv("JOBPILOT_MOCK"):
        return None
    from .cli import _MockGenerator
    return _MockGenerator(resume)


def _postings(cfg, prefs, live: bool = False, log=None):
    """Cached postings, or the live ladder when asked for.

    The ladder is the same one the CLI uses: retry each board, fall to the
    next, then serve cache marked stale. Its log is collected rather than
    printed, so the page can show which source actually answered - a run that
    quietly served last week's postings is the failure this project started
    from.
    """
    cache = str(ROOT / cfg["paths"]["cache"])
    if not live:
        return sm.search_cache(cache, prefs), False
    return sm.search_with_fallback(prefs, cfg, cache,
                                   log=(log if log is not None else print))


SECRET_RE = re.compile(
    r"((?:app_id|app_key|api[-_]?key|token|authorization)=)[^&\s\"']+", re.I)


def _note(message: str) -> str:
    """One ladder log line, made safe and short enough to read on a page.

    Job board errors quote the URL that failed, and for Adzuna that URL
    carries the credentials as query parameters. Those must not reach the
    browser, so they are stripped before anything is shown.
    """
    text = SECRET_RE.sub(r"\1***", message.strip())
    text = re.sub(r"^\[?(ok|fail|ladder|rag|dedupe|memory)\]?\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text[:220] + ("…" if len(text) > 220 else "")


# The postings the shortlist last showed. Evidence and tailoring address a
# posting by its position in that list, and a live search is not repeatable -
# querying the board again could return something different, so the objects
# themselves are kept rather than the query that found them.
_LAST_SEARCH: list = []


def _pick(cfg, prefs, n):
    postings = _LAST_SEARCH or _postings(cfg, prefs)[0]
    if not 1 <= n <= len(postings):
        raise HTTPException(404, f"posting {n} not found (1..{len(postings)}). "
                                 f"Reload the shortlist and try again.")
    return postings[n - 1]


# --------------------------------------------------------------------- api

@app.get("/api/shortlist")
def shortlist(live: bool = False):
    """Search, dedupe, score, rank - the whole read-only half of the pipeline.

    Every posting is returned with a `seen` flag rather than being dropped.
    On the command line, suppressing postings already reviewed is what you
    want, because the run is weekly. On a page someone can reload, silently
    returning nothing is indistinguishable from a broken search, so the
    filtering is shown and left to the reader.
    """
    cfg, prefs, resume = _cfg()
    notes: list[str] = []
    if live and os.getenv("JOBPILOT_DEMO"):
        raise HTTPException(403, "Live search is off on the shared demo. Run "
                                 "JobPilot locally with your own job board keys.")
    postings, fresh = _postings(cfg, prefs, live=live, log=lambda m: notes.append(_note(m)))
    notes.append(f"{len(postings)} postings loaded"
                 + ("" if live else " from the cached demo set"))

    memory = mem.Memory(str(ROOT / cfg["paths"]["memory_db"]))
    seen_before = set(memory.seen_keys())
    unique, exact_dups = sm.dedupe(postings, set())
    if exact_dups:
        notes.append(f"{len(exact_dups)} exact duplicate(s) removed")

    ddcfg = cfg.get("dedupe", {})
    if ddcfg.get("semantic", True) and len(unique) > 1:
        unique, merges = rt.collapse_near_duplicates(
            unique, thresholds=ddcfg.get("thresholds"),
            index_path=_index(cfg, resume), prefer=cfg["retrieval"]["backend"])
        for m in merges:
            notes.append(f"merged {len(m['merged'])} near-duplicate(s) into "
                         f"\"{m['kept']}\" (similarity {m['similarity']}, {m['backend']})")
    new = [p for p in unique if p.dedupe_key() not in seen_before]
    if seen_before:
        notes.append(f"{len(unique) - len(new)} already reviewed in an earlier run, "
                     f"kept visible and marked")
    memory.record_seen(unique)
    if not fresh:
        notes.append("these are cached postings and may be stale"
                     + (" - every live source failed" if live else ""))

    _, backend = rt.open_store(_index(cfg, resume), cfg["retrieval"]["backend"])
    rag = {"index_path": cfg["retrieval"]["index_path"], "k": cfg["retrieval"]["k"],
           "min_sim": cfg["retrieval"]["min_sim"], "backend": cfg["retrieval"]["backend"]}
    ranked = sc.rank(unique, prefs, resume, llm_model=None, rag=rag)
    new_keys = {p.dedupe_key() for p in new}

    bias = memory.learned_bias()
    if bias:
        notes.append("learned preferences applied: "
                     + ", ".join(f"{k}{v:+.2f}" for k, v in sorted(bias.items())
                                 if not k.startswith("company:")))
        for p, fs in ranked:
            adj = sum(5 * bias[a] for a in mem.Memory._attributes(p) if a in bias)
            if adj:
                fs.score = round(max(0.0, min(100.0, fs.score + adj)), 1)
                fs.rationale += f" | memory adj {adj:+.1f}"
        ranked.sort(key=lambda t: t[1].score, reverse=True)

    # First occurrence wins: the cache deliberately contains an exact duplicate,
    # and the CLI addresses postings by their first position.
    _LAST_SEARCH[:] = postings
    order: dict[str, int] = {}
    for i, p in enumerate(postings, 1):
        order.setdefault(p.dedupe_key(), i)
    return {
        "backend": backend,
        "fresh": fresh,
        "demo": bool(os.getenv("JOBPILOT_DEMO")),
        "live_available": bool(os.getenv("ADZUNA_APP_ID")) and not os.getenv("JOBPILOT_DEMO"),
        "notes": notes,
        "postings": [{
            "n": order.get(p.dedupe_key()),
            "title": p.title, "company": p.company, "location": p.location,
            "url": p.url, "score": fs.score, "flags": fs.flags,
            "rationale": fs.rationale,
            "seen": p.dedupe_key() not in new_keys,
            "duplicates": [f"{d['title']} - {d['company']}"
                           for d in (getattr(p, "duplicates", None) or [])],
        } for p, fs in ranked],
    }


@app.get("/api/evidence/{n}")
def evidence(n: int):
    """Every requirement, the resume lines behind it, and the gaps."""
    cfg, prefs, resume = _cfg()
    p = _pick(cfg, prefs, n)
    recs = rt.evidence_for_jd(p.description, _index(cfg, resume),
                              k=cfg["retrieval"]["k"],
                              min_sim=cfg["retrieval"]["min_sim"],
                              prefer=cfg["retrieval"]["backend"])
    return {
        "title": f"{p.title} - {p.company}",
        "min_sim": cfg["retrieval"]["min_sim"],
        "requirements": [{
            "requirement": r["requirement"],
            "supported": bool(r["evidence"]),
            "evidence": [{"sim": round(h["sim"], 3), "section": h["section"],
                          "text": h["text"]} for h in r["evidence"][:3]],
        } for r in recs],
    }


@app.post("/api/tailor/{n}")
def tailor(n: int):
    """Tree-of-Thought tailoring. Returns every branch, including the pruned ones."""
    cfg, prefs, resume = _cfg()
    p = _pick(cfg, prefs, n)
    if sm.looks_truncated(p.description):
        raise HTTPException(422,
            "This posting's description is truncated - the job board returned "
            "only its opening, so the requirements are not in the data. "
            "Tailoring against it would score you on the company's "
            "introduction. Open the posting and paste the full description, "
            "or pick one with a complete description.")
    index_path = _index(cfg, resume)
    ev = rt.evidence_for_jd(p.description, index_path, k=cfg["retrieval"]["k"],
                            min_sim=cfg["retrieval"]["min_sim"],
                            prefer=cfg["retrieval"]["backend"])
    winner, branches = tt.tailor(p, ev, cfg, generator=_generator(resume),
                                 resume_text=resume)
    memory = mem.Memory(str(ROOT / cfg["paths"]["memory_db"]))
    memory.record_branches(p, branches)

    folder = None
    if winner:
        folder = pkg.write_package(p, winner, branches, ev, resume, cfg,
                                   str(ROOT / cfg["paths"].get("applications",
                                                               "applications")))
        md = Path(folder) / "resume_tailored.md"
        pkg.to_docx(md.read_text(), str(md.with_suffix(".docx")))

    return {
        "title": f"{p.title} - {p.company}",
        "supported": sum(1 for r in ev if r["evidence"]),
        "requirements": len(ev),
        "gaps": [r["requirement"] for r in ev if not r["evidence"]],
        "branches": [b.to_row() for b in branches],
        "winner": None if not winner else {
            "strategy": winner.strategy,
            "draft": winner.draft,
        },
        "folder": None if not folder else Path(folder).name,
        "generated_by": "offline generator" if _generator(resume) else "model",
    }


@app.post("/api/decide/{n}")
def decide(n: int, decision: str, reason: str = ""):
    """Record what the user did. 'approved' means the user sent it, not the agent."""
    if decision not in ("approved", "rejected"):
        raise HTTPException(400, "decision must be 'approved' or 'rejected'")
    cfg, prefs, _ = _cfg()
    p = _pick(cfg, prefs, n)
    memory = mem.Memory(str(ROOT / cfg["paths"]["memory_db"]))
    memory.record_decision(p, decision, reason)
    memory.set_status(p.dedupe_key(),
                      "submitted" if decision == "approved" else "declined")
    return {"recorded": decision, "posting": f"{p.title} - {p.company}",
            "learned_bias": memory.learned_bias()}


@app.get("/api/memory")
def memory_stats():
    cfg, _, _ = _cfg()
    memory = mem.Memory(str(ROOT / cfg["paths"]["memory_db"]))
    cols = ("posting", "branch_id", "status", "cut_reason", "coverage", "words", "rank")
    return {"stats": memory.stats(), "learned_bias": memory.learned_bias(),
            "branches": [dict(zip(cols, row)) for row in memory.branch_log(limit=25)]}


@app.post("/api/resume/preview")
async def resume_preview(file: UploadFile = File(...)):
    """Convert an uploaded resume to the structured Markdown, for review.

    Nothing is stored. The conversion is a guess about where the headings
    are, and a wrong guess quietly weakens every score afterwards, so it is
    returned for the user to correct rather than written straight to disk.
    """
    data = await file.read()
    if len(data) > 2_000_000:
        raise HTTPException(413, "That file is larger than 2 MB - resumes should "
                                 "not be. Check you picked the right file.")
    try:
        lines = ing.extract(file.filename or "", data)
        markdown, warnings = ing.to_markdown(lines)
    except RuntimeError as e:
        raise HTTPException(400, str(e))

    health = nz.index_health(rt.chunk_resume(markdown))
    return {"filename": file.filename, "markdown": markdown,
            "warnings": warnings, "health": health,
            "can_save": not os.getenv("JOBPILOT_DEMO")}


@app.post("/api/resume/save")
def resume_save(payload: dict):
    """Write the reviewed Markdown to the private profile and reindex."""
    if os.getenv("JOBPILOT_DEMO"):
        raise HTTPException(403, "This is the shared demo, so the profile is "
                                 "read-only. Run JobPilot locally to use your "
                                 "own resume.")
    markdown = (payload or {}).get("markdown", "").strip()
    if len(markdown) < 80:
        raise HTTPException(400, "That is too short to be a resume.")

    private = ROOT / "data" / "profile" / "private"
    private.mkdir(parents=True, exist_ok=True)
    target = private / "master_resume.md"
    target.write_text(markdown + ("\n" if not markdown.endswith("\n") else ""))

    cfg, _, _ = _cfg()
    index_path = cfg["retrieval"]["index_path"]
    shutil.rmtree(index_path, ignore_errors=True)
    n, backend = rt.build_index(markdown, index_path,
                                prefer=cfg["retrieval"]["backend"])
    health = nz.index_health(rt.chunk_resume(markdown))
    return {"saved_to": str(target.relative_to(ROOT)), "chunks": n,
            "backend": backend, "health": health}


@app.get("/api/preferences")
def preferences_get():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    from .cli import profile_paths
    _, prefs_path, _ = profile_paths(cfg)
    data = yaml.safe_load(prefs_path.read_text()) or {}
    return {"preferences": data,
            "is_default": prefs_path.name == "preferences.yaml"
                          and "private" not in str(prefs_path),
            "can_save": not os.getenv("JOBPILOT_DEMO"),
            "industries": pf.INDUSTRIES}


@app.post("/api/preferences/parse")
def preferences_parse(payload: dict):
    """Turn a sentence into form fields. Pattern matching, not a model call.

    The target is a small typed schema, so the work can be checked, and
    checkable work runs in code here. It also means setting JobPilot up never
    depends on a free-tier model being available.
    """
    text = (payload or {}).get("text", "")
    if not text.strip():
        raise HTTPException(400, "Nothing to read.")
    fields, notes = pf.parse(text)
    return {"fields": fields, "notes": notes}


@app.post("/api/preferences")
def preferences_save(payload: dict):
    if os.getenv("JOBPILOT_DEMO"):
        raise HTTPException(403, "This is the shared demo, so preferences are "
                                 "read-only. Run JobPilot locally to use your own.")
    clean, errors = pf.validate(payload or {})
    if errors:
        raise HTTPException(400, "; ".join(errors))
    private = ROOT / "data" / "profile" / "private"
    private.mkdir(parents=True, exist_ok=True)
    target = private / "preferences.yaml"
    target.write_text(yaml.safe_dump(clean, sort_keys=False, allow_unicode=True))
    return {"saved_to": str(target.relative_to(ROOT)), "preferences": clean}


@app.post("/api/reset")
def reset():
    """Clear the demo's memory so the page can be replayed from the start.

    Only available when no API key is configured, which is the public demo
    case. On a real installation the decision history is the point, and
    wiping it from a web request would be the wrong thing to allow.
    """
    if os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(403, "reset is disabled when a live key is configured")
    db = ROOT / _cfg()[0]["paths"]["memory_db"]
    if db.exists():
        db.unlink()
    return {"reset": True}


@app.get("/api/package/{folder}/{name}")
def download(folder: str, name: str):
    """Serve a prepared file. Names are fixed, so a path cannot be walked."""
    if name not in ("resume_tailored.docx", "resume_tailored.md", "REVIEW.md"):
        raise HTTPException(404, "unknown file")
    root = (ROOT / _cfg()[0]["paths"].get("applications", "applications")).resolve()
    path = (root / folder / name).resolve()
    if not str(path).startswith(str(root)) or not path.exists():
        raise HTTPException(404, "not prepared yet")
    return FileResponse(path, filename=name)


@app.get("/", response_class=HTMLResponse)
def index_page():
    return (Path(__file__).parent / "static" / "index.html").read_text()
