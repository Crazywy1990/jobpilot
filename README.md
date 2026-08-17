# JobPilot - A Human-in-the-Loop Job Application Agent

CMU Agentic AI Program capstone project (Ying Wu, 2026).

JobPilot searches recent job openings, ranks them by fit against a user
profile, tailors the user's resume to selected postings, and assembles
application packages. A human reviews and confirms every package before
anything is submitted; nothing is ever sent autonomously.

## Status
Week 3: retrieval-grounded scoring. The master resume is chunked and indexed
in a vector store (ChromaDB, with a dependency-free lexical fallback); each job
description is split into requirement-sized chunks and matched against that
index. Requirements with no supporting evidence above the similarity threshold
are reported as explicit gaps instead of quietly averaging away, and LLM
rationales are grounded in retrieved evidence rather than the whole resume.
Earlier layers: search with resilience ladder (retry, Adzuna<->USAJobs switch,
stale-marked cache fallback), dedupe memory, heuristic scoring.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m jobpilot.cli index        # build the resume vector index
PYTHONPATH=src python -m jobpilot.cli run          # offline demo, retrieval ON
PYTHONPATH=src python -m jobpilot.cli run --no-rag # same run, retrieval OFF (comparison)
PYTHONPATH=src python -m jobpilot.cli evidence 1   # show retrieved evidence per requirement
PYTHONPATH=src python -m jobpilot.cli run --live --llm  # live + grounded LLM rationales
PYTHONPATH=src python -m jobpilot.cli index --normalize # split compound bullets, report index health
PYTHONPATH=src python -m jobpilot.cli tailor 1          # Tree-of-Thought tailoring for posting 1
PYTHONPATH=src python -m jobpilot.cli tailor 1 --no-tot # single-draft baseline for comparison
```

To use live data: copy `.env.example` to `.env`, add your free Adzuna keys
(https://developer.adzuna.com/), and set `sources: [adzuna]` in `config.yaml`.

## Architecture (current)
```
preferences.yaml ─┐
                  ├─> search (cache | adzuna | usajobs) ─> normalize ─> dedupe vs seen-db
master_resume.md ─┘        │
      │                    v
      └─> chunk + embed ─> vector index ─> per-requirement retrieval ─> grounded score
                                                   │
                                                   └─> evidence ─> LLM rationale (top N) (Module 2)
master_resume.md ─┘
```

## Roadmap (one layer per program module)
| Module | Layer |
|--------|-------|
| 2 | DONE - Fit scoring/ranking + resilience ladder |
| 3 | DONE - RAG scoring + SQLite memory + semantic dedupe |
| 4 | DONE - Tree-of-Thought tailoring (BFS b=3, 2-stage evaluation) |
| 5 | Multi-agent split: Searcher / Matcher / Writer / Reviewer |
| 6 | Guardrails: confirmation gate, truthfulness checks, logging |
| 7 | Evaluation, final report, presentation |

## Data policy
All profile data in this repository is synthetic. Real personal data lives
only in `data/profile/private/`, which is gitignored.

## Retrieval design (Module 3)

| Choice | Value | Why |
|---|---|---|
| Indexed corpus | master resume, ~11 chunks | the only trustworthy source of the user's experience |
| Resume chunking | one bullet / sentence per chunk | matches the granularity of a job requirement |
| Query unit | JD split into ~28-word requirement chunks (max 10) | retrieve per requirement, not per posting |
| Results per query | k = 4 | enough for a requirement stated several ways; small enough to stay precise |
| Similarity floor | min_sim = 0.25 | below this, a requirement is reported as unsupported rather than falsely grounded |
| Backends | ChromaDB (default) / lexical TF-IDF fallback | retrieval degrades instead of failing the run |

See `docs/retrieval_impact.txt` for the same postings scored with retrieval off and on.

## Vector store choice: ChromaDB, with FAISS as the documented alternative

| | ChromaDB (chosen) | FAISS (considered) |
|---|---|---|
| What it is | embedded vector database | similarity-search library |
| Included | storage, metadata, local embedding model, persistence | index only - bring your own embeddings, id/text mapping, persistence |
| Setup cost | ~6 lines to index and query | more wiring, plus a separate embedding model |
| Strength | developer speed at small scale | ANN search over very large corpora; smaller install footprint |

The indexed corpus is the master resume: ~11 chunks. Approximate nearest
neighbour search is irrelevant at that size - brute-force cosine over 11
vectors is microseconds - so the deciding factor was packaging, not speed.
Chroma bundles the embedding model, metadata (section names), and on-disk
persistence, which keeps the retrieval module small.

FAISS becomes the better choice in two situations this project could reach:

1. **Corpus growth** - if every job description ever seen is indexed rather
   than only the resume, the corpus grows to hundreds of thousands of chunks.
2. **Deployment size** - Chroma pulls in onnxruntime and related packages
   (hundreds of MB). Free hosting tiers used in Modules 5-6 have size limits
   where `faiss-cpu` + `sentence-transformers` is a lighter combination.

Because structured data already lives in SQLite, a FAISS + SQLite pairing
would be a clean swap: FAISS holds the vectors, SQLite holds the chunk text
and metadata. The retrieval module isolates the store behind `open_store()`,
so the change would be one new class, not a rewrite.

## Memory design (Module 3)

Two stores, split by the kind of question each answers:

| Store | Holds | Question it answers |
|---|---|---|
| ChromaDB vector index | resume chunks | "what in my experience resembles this requirement?" (approximate) |
| SQLite (`data/cache/jobpilot.db`) | postings seen, decisions, learned preferences, application status | "has this posting come up before, and what did I decide?" (exact) |

SQLite tables: `postings_seen`, `decisions`, `prefs_learned`, `applications`.
Learned preferences need >= 3 decisions on an attribute before they influence
ranking (+/-5 points), so a single session cannot rewrite the profile.

```bash
PYTHONPATH=src python -m jobpilot.cli decide 1 rejected --reason "onsite 3 days"
PYTHONPATH=src python -m jobpilot.cli memory
```

See `docs/memory_impact.txt` for observed behavior.

## Semantic near-duplicate collapsing

Exact `title::company` dedupe misses the same job listed twice under different
company strings (observed live: "PNC" and "PNC Bank" posting one role). The
agent embeds `title + company + description`, greedily clusters postings above
a similarity threshold, keeps the fullest description as the representative,
and attaches the others as `also posted as` alternates. Merged twins are also
written to `postings_seen`, so the alternate does not resurface next week.

Thresholds are backend-specific by design (`config.yaml`): sentence embeddings
score paraphrases ~0.90+, TF-IDF scores the same pair ~0.70.
See `docs/dedupe_impact.txt`.

## Tree-of-Thought tailoring (Module 4)

Branching is used for one step only: writing a tailored resume for an approved
posting. Search, dedupe, memory, and scoring stay deterministic, because they
have one correct answer and nothing to compare.

```
posting + retrieved evidence
        |
        v  one call proposes b=3 DISTINCT strategies (propose, not sample)
   [s1]   [s2]   [s3]              <- level 1: thoughts
     |      |      |
     v      v      v  one draft each
   [d1]   [d2]   [d3]              <- level 2: nodes
     |      |      |
     +--- stage 1 (no model): grounding gate + coverage >= 50%
     |         unsupported claim  -> PRUNED (hard failure)
     |         coverage too low   -> PRUNED
     v
   survivors --- stage 2 (model): critic ranks and votes
                 ties: higher coverage -> shorter -> show the user both
```

Only the deterministic checks may remove a branch. The critic can reorder
survivors but never discard one, so a weak evaluator cannot silently throw away
the best draft. Every branch, including pruned ones, is written to the
`branches` table in SQLite with its scores and cut reason.

| Setting (`config.yaml`) | Default | Meaning |
|---|---|---|
| `tot.breadth` | 3 | strategies proposed per posting |
| `tot.depth` | 2 | strategy -> draft |
| `tot.max_words` | 200 | length budget for a draft |
| `tot.min_coverage` | 0.5 | prune drafts covering under half the supported requirements |
| `tot.early_stop` | true | stop if the first draft is fully grounded and complete |

Cost: 5 model calls per approved posting (1 propose + 3 drafts + 1 vote), fewer
with early stop. `models.tailor` uses the strong free model; `models.critic` can
be a smaller one.

See `docs/tot_impact.txt` for a recorded run with a branch pruned for inventing
experience.

## Resume normalization (answers Checkpoint 3.1 feedback)

`index --normalize` splits compound bullets into one accomplishment each before
indexing. The splitter may split and rephrase but never add: every produced
chunk must be a subset of the original bullet's content terms, or the split is
rejected. Indexing then prints an index health report (chunk count, median
words, share of chunks carrying multiple action verbs) and warns when coverage
scores should not be trusted.
