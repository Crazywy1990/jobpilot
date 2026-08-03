# JobPilot - A Human-in-the-Loop Job Application Agent

CMU Agentic AI Program capstone project (Ying Wu, 2026).

JobPilot searches recent job openings, ranks them by fit against a user
profile, tailors the user's resume to selected postings, and assembles
application packages. A human reviews and confirms every package before
anything is submitted; nothing is ever sent autonomously.

## Status
Week 2: full search -> dedupe -> fit-score -> ranked shortlist pipeline.
Resilience ladder implemented (retry, source switch Adzuna<->USAJobs,
cache fallback marked stale). Heuristic scorer always on; optional LLM
rationales via OpenRouter for top postings. One layer added per module.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m jobpilot.cli run           # offline demo on cached postings
PYTHONPATH=src python -m jobpilot.cli run --live    # live sources with fallback ladder
PYTHONPATH=src python -m jobpilot.cli run --live --llm  # + LLM fit rationales
```

To use live data: copy `.env.example` to `.env`, add your free Adzuna keys
(https://developer.adzuna.com/), and set `sources: [adzuna]` in `config.yaml`.

## Architecture (current)
```
preferences.yaml ─┐
                  ├─> search (cache | adzuna) ─> normalize ─> dedupe vs seen-db ─> ranked list (Module 2)
master_resume.md ─┘
```

## Roadmap (one layer per program module)
| Module | Layer |
|--------|-------|
| 2 | DONE - Fit scoring/ranking + resilience ladder |
| 3 | RAG: retrieval-grounded resume tailoring |
| 4 | Tree-of-Thought tailoring strategies with scoring |
| 5 | Multi-agent split: Searcher / Matcher / Writer / Reviewer |
| 6 | Guardrails: confirmation gate, truthfulness checks, logging |
| 7 | Evaluation, final report, presentation |

## Data policy
All profile data in this repository is synthetic. Real personal data lives
only in `data/profile/private/`, which is gitignored.
