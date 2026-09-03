# Using JobPilot for a real job search

The repository ships with a synthetic persona so it can be public. This is how
to point it at your own resume and real postings.

**Read the privacy section first.** Your resume text is sent to a hosted model.

---

## 1 · Load your résumé

**The easy way — upload it.** Start the web UI:

```bash
PYTHONPATH=src uvicorn jobpilot.web:app --reload
```

Open http://127.0.0.1:8000, go to the **Set up** tab, and pick your `.docx`,
`.pdf`, `.txt` or `.md` file. It converts to the structure JobPilot indexes and
shows you the result in an editable box, along with a health check on how well
it will chunk.

**Read it before saving.** The conversion is a guess about where your headings
are, and a wrong guess quietly weakens every score afterwards. Fix anything that
came out wrong, then press *Save and rebuild the index*. It writes to
`data/profile/private/`, which is gitignored and cannot be committed, and
reindexes immediately.

Old `.doc` files need saving as `.docx` in Word first. A scanned PDF has no text
to extract and will say so.

**The manual way.** Put the file at `data/profile/private/master_resume.md`
yourself. Anything in that folder is picked up in preference to the synthetic
persona. Structure matters more than formatting — the resume is split into
chunks, and the chunks are what gets matched against job requirements:

```markdown
# Your Name
City, State | email | phone | linkedin

## Summary
Two or three sentences.

## Experience
### Job Title - Company (2022-present)
- One achievement per bullet, with the tool and the outcome
- Another achievement, ideally with a number you can defend

### Earlier Title - Earlier Company (2019-2022)
- ...

## Skills
SQL, Python, Tableau, ... (comma separated, one line)

## Education
### Degree - Institution (year)
```

Two rules that come from how the matching works:

- **One idea per bullet.** A bullet doing three things matches everything
  weakly. Run `index --normalize` and it will try to split compound bullets and
  tell you how healthy the result is.
- **Only write what you can defend in an interview.** Everything in this file
  is treated as ground truth — the grounding check permits any claim it can
  trace back to a line here.

## 2 · Set your preferences

**In the web UI**, the same **Set up** tab has a preferences form under the
résumé box. Either fill the fields in, or describe what you want in one line
and press *Read it*:

> senior analytics roles in healthcare, remote or Pittsburgh, PA, at least 120k

That fills the form in for you to check. It is matched by pattern rather than
by a model, so it costs nothing and works when the free tier does not — but it
will miss things, which is why you review the fields rather than the sentence.

Saving re-scores the shortlist immediately, so you can watch a salary floor or
a location change move postings around.

**Or edit the file directly:**

```bash
cp data/profile/preferences.yaml data/profile/private/preferences.yaml
```

Then edit your private copy:

```yaml
name: Your Name
target_titles:            # matched against posting titles
  - Data Analyst
  - Analytics Manager
industries:
  - Healthcare
locations:                # "Remote" is matched as a location
  - Pittsburgh, PA
  - Remote
country: us
work_arrangement: [remote, hybrid]
salary_min: 95000
salary_max: 140000
```

Postings outside your locations or below `salary_min` are not hidden — they are
flagged and scored down, so you can still see them and disagree.

## 3 · Get job board keys

Adzuna's free tier is enough for personal use. Register at
[developer.adzuna.com](https://developer.adzuna.com/), then:

```bash
cp .env.example .env
```

and fill in:

```
ADZUNA_APP_ID=your_id
ADZUNA_APP_KEY=your_key
OPENROUTER_API_KEY=your_key      # optional, see privacy below
USAJOBS_EMAIL=you@example.com    # only if you want federal postings
```

USAJobs works without a key but wants a real email in the User-Agent header.

Adjust how far back to search in `config.yaml`:

```yaml
search:
  results_per_source: 20
  days_back: 7          # a week is right for a weekly run
```

## 4 · Build the index from your resume

```bash
rm -rf data/cache/index-private
PYTHONPATH=src python -m jobpilot.cli index --normalize
```

A private resume gets its own index at `data/cache/index-private`, so it is
never scored against an index built from the synthetic one.

It prints an index health check. If it warns that chunks are too long or too
compound, fix the resume before trusting any score — bad chunks produce bad
matches quietly, which is the failure mode this check exists to catch.

## 5 · The weekly loop

```bash
PYTHONPATH=src uvicorn jobpilot.web:app --reload
```

Open http://127.0.0.1:8000. Or on the command line:

```bash
PYTHONPATH=src python -m jobpilot.cli run --live --llm
```

Then, for each posting worth pursuing:

1. **Read the shortlist.** Scores are out of 100: title match, requirement
   coverage, location, salary. Flags name what is wrong.
2. **Check the evidence** before spending model calls. If a posting shows three
   unsupported requirements, that is the system telling you the match is weak —
   often more useful than the score.
3. **Tailor** the ones you actually want. Five model calls each.
4. **Read the package.** `REVIEW.md` lists the strategy chosen, every branch
   including the rejected ones, and the gaps. Then read
   `resume_tailored.docx` line by line.
5. **Apply yourself**, on the employer's site. Nothing in this system submits.
6. **Record what you did:** `cli approve N` or `cli reject N --reason "..."`.

Step 6 is the one that is easy to skip and worth not skipping. After three
consistent decisions the ranking starts adjusting — reject enough onsite roles
and remote ones move up on their own.

## 6 · What to expect, honestly

**Your resume goes to a hosted model.** With `--llm`, the retrieved chunks of
your resume are sent to OpenRouter. Free tiers commonly reserve the right to
use requests for training — check the current policy before sending a real
resume, and treat it as you would any third-party service. If that is not
acceptable, run without `--llm`: retrieval, scoring, gap detection, and
deduplication are all local, and you lose only the drafting.

**Free-tier models are unreliable.** During development one model was withdrawn
from the free tier without notice and another returned "service temporarily
overloaded". The system degrades rather than failing — a missing draft is a
pruned branch, a missing vote falls back to coverage — but expect it.

**The tailored resume is a draft.** It reorders and rewrites your own bullets
toward one posting. It cannot add experience you do not have, by design, so a
posting with real gaps produces a resume with real gaps. That is information,
not a defect.

**Coverage is a similarity score, not judgment.** A bullet can be technically
supported and still be the wrong thing to lead with for a particular employer.
That is what your review is for.

**Adzuna's free tier truncates descriptions.** You get the opening of a posting
— often the office list, a requisition number and a paragraph about the company
— and it stops before any requirement appears. Those postings are flagged
`description_truncated`, and tailoring refuses to run on them rather than
scoring you against a mission statement. You can still use the shortlist to
rank by title, location and salary; requirement coverage needs the full text.
USAJobs returns complete descriptions, so federal postings work end to end.

**Two boards is not the whole market.** Adzuna and USAJobs miss plenty,
including most postings that only ever appear on a company's own careers page.

## 7 · Keeping your data out of the repo

Already handled, but worth verifying before you push:

```bash
git status --short          # your private folder should not appear
git check-ignore -v data/profile/private/master_resume.md .env
```

`applications/` is also gitignored, so prepared packages containing your real
resume never get committed either.
