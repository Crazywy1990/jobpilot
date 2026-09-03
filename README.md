# JobPilot — A Human-in-the-Loop Job Application Agent

CMU School of Computer Science Executive Education, Agentic AI Program capstone
(Ying Wu, 2026).

JobPilot searches recent job postings, ranks them against a master resume,
tailors a resume for the postings you approve, and assembles an application
package. **It cannot submit anything.** There is no submit tool in the codebase,
only a folder it writes to, so the last step is always a person.

All data in this repository is synthetic. The persona "Jordan Lee" stands in for
a real resume.

---

## The problem

Tailoring a resume properly for each posting takes about an hour, and a generic
resume gets filtered out. The obvious fix is to automate applying — and that is
the fix this project deliberately does not build. A bad job match wastes your
time. A resume claiming experience you do not have goes out under your name and
cannot be taken back. So JobPilot compresses the search work and keeps the
responsibility where it belongs.

## Architecture

```
preferences.yaml ─┐
                  ├─> Searcher   adzuna → usajobs → cache (marked stale)
                  │              exact dedupe, then semantic near-duplicate collapse
master_resume.md ─┤
                  ├─> Matcher    JD split into requirements; resume evidence
                  │              retrieved per requirement; coverage scored;
                  │              unsupported requirements named as gaps
                  │
                  ▼
            ══ YOU APPROVE WHICH POSTINGS GET TAILORED ══
                  │
                  ├─> Writer     3 strategies → 3 drafts (Tree-of-Thought)
                  ├─> Verifier   every claim checked against the resume index;
                  │              unsupported bullets removed; weak drafts pruned
                  ├─> Reviewer   votes for one survivor; ties escalate
                  │
                  ▼
            applications/<job>/  resume_tailored.md · .docx · REVIEW.md
                  │
            ══ YOU READ IT AND SEND IT YOURSELF ══
                  │
                  └─> SQLite     seen postings · decisions · learned preferences
                                 · every branch with its cut reason
```

| Component | Runs on | What it decides |
|---|---|---|
| Searcher | code | Queries the boards, normalizes, works down the fallback ladder, collapses duplicates |
| Matcher | retrieval (+ optional rationale from the large model) | Scores coverage and names gaps. Ranks and flags; never rewrites |
| Writer | large model | Proposes three strategies, writes one draft each, from retrieved evidence only |
| Verifier | code | Checks claims, prunes and repairs. The only part that can delete a draft |
| Reviewer | small model, with a fallback list | Votes between drafts that already passed. Ties escalate, and a draft better on both coverage and grounding overrules the vote |
| You | human | Approve postings, read the package, send the application |

The rule behind that split: **how much a step may decide depends on whether its
work can be checked.** Checking a claim against a resume is exact, so it runs in
code. Choosing between drafts that already passed cannot be verified the same
way, but a wrong choice only costs a weaker resume, so a small model decides.
Anything that can be neither checked nor undone stays with the human.

## Setup

```bash
git clone https://github.com/Crazywy1990/jobpilot.git
cd jobpilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m jobpilot.cli index          # build the resume index
```

Everything below runs offline against cached synthetic postings. No API key is
needed to review the project.

**Optional — live postings:** copy `.env.example` to `.env` and add free
[Adzuna](https://developer.adzuna.com/) keys.
**Optional — real model calls:** add `OPENROUTER_API_KEY` to `.env`. Without it,
a deterministic offline generator is used, so every run is reproducible.

## Usage

### Web UI

```bash
PYTHONPATH=src uvicorn jobpilot.web:app --reload    # http://127.0.0.1:8000
```

Five tabs: the ranked shortlist with flags and gaps, the evidence behind any
score, the prepared package with every Tree-of-Thought branch — including the
pruned ones and why they were cut — plus a Word download, a Memory tab showing
decisions and the branch audit trail, and a **Set up** tab
that converts an uploaded `.docx` or `.pdf` résumé into the indexed format and
collects your search preferences. Both show you what they worked out before
anything is saved. Nothing on the page submits an application.

Preferences can be typed into the form or described in a sentence — *"senior
analytics roles in healthcare, remote or Pittsburgh, PA, at least 120k"* — which
is parsed by pattern matching, not a model call, and fills the form for you to
check. Saving re-scores the shortlist immediately.

### Command line

```bash
PYTHONPATH=src python -m jobpilot.cli index --normalize  # split compound bullets, report index health
PYTHONPATH=src python -m jobpilot.cli run                # search, dedupe, score, rank
PYTHONPATH=src python -m jobpilot.cli run --include-seen  # score reviewed postings again, marked
PYTHONPATH=src python -m jobpilot.cli run --no-rag --include-seen  # same postings, retrieval off
PYTHONPATH=src python -m jobpilot.cli run --live --llm   # live postings + grounded LLM rationales
PYTHONPATH=src python -m jobpilot.cli evidence 1         # the evidence behind posting 1's score
PYTHONPATH=src python -m jobpilot.cli tailor 1 --docx    # Tree-of-Thought tailoring + Word export
PYTHONPATH=src python -m jobpilot.cli tailor 1 --no-tot  # single-draft baseline, for comparison
PYTHONPATH=src python -m jobpilot.cli approve 1          # record that YOU sent it
PYTHONPATH=src python -m jobpilot.cli memory             # decisions and learned preferences
```

`JOBPILOT_MOCK=1` forces the offline generator even when a key is present.

### Evaluation

```bash
PYTHONPATH=src python scripts/evaluate.py           # deterministic, no model calls
PYTHONPATH=src python scripts/evaluate.py --llm     # same measures against real models
```

## Using it for a real job search

See **[USING_IT.md](USING_IT.md)**. Short version: put your real resume in
`data/profile/private/` (gitignored, and picked up automatically in preference
to the synthetic persona), add Adzuna keys to `.env`, rebuild the index, and
run. Read the privacy section first — with `--llm`, chunks of your resume are
sent to a hosted model.

## What to look at first

| Path | What it shows |
|---|---|
| `docs/evaluation_results.txt` | Groundedness, invented figures, coverage, prune and repair rates over the fixed posting set |
| `docs/retrieval_impact.txt` | The same postings scored with retrieval off, then on — the shortlist reorders |
| `docs/tot_impact.txt` | One draft vs. three branches, captured earlier in the project; `evaluation_results.txt` has the current run |
| `docs/dedupe_impact.txt` | "PNC" and "PNC Bank" collapsed into one review; similarity margins |
| `docs/memory_impact.txt` | Three onsite rejections change next week's ranking (captured on an earlier, smaller posting set) |
| `docs/sample_package/` | A prepared package: the tailored resume and the review sheet, with gaps and branches |
| `src/jobpilot/tot.py` | The guardrails: grounding gate, exact-match number check, narration stripping, repair |

## Guardrails

- **No submit path.** A structural limit, not an instruction a model could ignore.
- **Grounding gate.** Every bullet must be supported by a line in the real resume, or it is deleted.
- **Numbers checked exactly.** A figure must appear in the resume word for word — "reduced effort by 40 percent" reads like a real resume line, and a meaning-based check would accept it.
- **Postings validated.** A source returning mostly malformed postings is treated as broken rather than scored.
- **Narration stripped.** Reasoning models narrate; in one run that narration was counted as resume bullets. It is removed before anything is scored.
- **Fallback ladder.** A run finishes on cached postings when a board fails, and cached results are always marked stale.
- **Index health check.** Warns when the resume produces chunks too poor to score against.
- **Audit trail.** Every branch is stored with its cut reason, including the rejected ones.

## Layout

```
src/jobpilot/       search · score · retrieval · tot · package · memory · normalize · cli · web
data/profile/       synthetic resume and preferences
data/cache/         cached postings used for reproducible runs
docs/               evaluation results, before/after evidence, sample package
scripts/evaluate.py the metrics run
scripts/freeze_index.py  records ChromaDB's results so the 512 MB demo host can
                    replay them instead of loading the model; see DEPLOY.md
Dockerfile          demo image (offline generator, no key baked in)
render.yaml         free-tier deployment for the public demo; see DEPLOY.md
```

Built with Python 3 and no agent framework — about 3,600 lines, so every
guardrail is a line of code you can point at. Retrieval uses ChromaDB with
all-MiniLM-L6-v2, falling back to a dependency-free TF-IDF store; memory is
SQLite; model calls go to OpenRouter's free tier; the `.docx` writer is standard
library only.

## Limitations

The evaluation set is eight synthetic postings — enough to show a layer changes
behavior, not enough for a general claim. There is no automated test suite yet.
Grounding is a similarity check, so a bullet that is technically supported but
misleading for a particular employer still passes and depends on a person
reading it. Resume evidence is sent to a hosted model, so a real user should
know part of their document leaves their machine.
