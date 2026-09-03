# Deploying the demo

The container runs with no API key, so the public demo uses the deterministic
offline generator: reproducible, free, and unable to call out to a model.
Live job search is disabled on the demo as well, so the shared instance always
scores the same eight cached postings.

## Render (free tier)

Render's free plan runs a Dockerfile with no credit card, so this is the
default.

1. Push this repository to GitHub.
2. At [render.com](https://render.com), **New → Web Service**, connect the
   repository, and choose the **Docker** runtime. `render.yaml` already sets the
   plan, the health check, and `JOBPILOT_DEMO=1`, so nothing needs filling in.
3. The build is quick: the image has no ChromaDB and downloads no model. See
   below for why.
4. The URL is `https://<service-name>.onrender.com`.

The instance sleeps after 15 minutes of inactivity and takes 30–50 seconds to
wake, so warn anyone you send the link to.

### Why the image has no ChromaDB

The free plan has 512 MB of RAM. Loading the sentence-transformer model there
gets the process killed — the service builds, answers one request, then dies
with exit 137.

Falling back to the TF-IDF store would fit easily, but it is a different
similarity measure: the demo would have reported five prepared packages where
the report says three, and a 40% prune rate where the report says 44%. A demo
that contradicts its own write-up is worse than no demo.

So the demo replays instead. It is a fixed résumé and a fixed set of cached
postings drafted by a deterministic generator, which means every text that will
ever be embedded is known in advance. `scripts/freeze_index.py` embeds them on
a machine that has the model and records **what ChromaDB returned** — the
results, not the vectors, so no similarity maths is reimplemented and the
replay cannot drift. The recording is committed as
`data/cache/frozen_index.json` and the image ships it.

Rebuild it whenever the résumé, the cached postings, or the chunking changes:

```bash
PYTHONPATH=src python scripts/freeze_index.py
```

It refuses to write anything unless replaying it reproduces the ChromaDB
evaluation exactly, so a stale recording fails on your machine rather than on
the demo. `scripts/verify_frozen.py` runs during the Docker build and fails the
build if any requirement in the cached postings is missing from the recording.

The shortlist names the backend as `chromadb (precomputed)`, so a visitor can
see what they are looking at.

## Hugging Face Spaces

Hugging Face now restricts the Docker SDK to paid accounts, and free accounts
get ZeroGPU with the Gradio SDK only. JobPilot is a FastAPI app with its own
front end, not a Gradio app, so a Space requires a PRO subscription. With one,
create the Space with the **Docker** SDK, add this frontmatter to the Space's
own `README.md`:

```
---
title: JobPilot
emoji: 📄
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
---
```

and push:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/jobpilot
git push space main
```

## Notes

- Do not set `OPENROUTER_API_KEY` on the deployment. Without it the app runs the
  offline generator, and the `/api/reset` endpoint stays available so visitors
  can replay the demo from the start.
- The container writes the resume index, the SQLite memory database, and
  prepared packages inside itself. That state resets whenever the service
  restarts, which is the behavior you want for a demo — though it also means
  one visitor's decisions are visible to the next until it does.
- Running locally is the same image:

  ```bash
  docker build -t jobpilot . && docker run -p 7860:7860 jobpilot
  ```
