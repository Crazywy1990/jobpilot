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
3. The first build takes several minutes — it installs ChromaDB and downloads
   the embedding model into the image.
4. The URL is `https://<service-name>.onrender.com`.

**Two things to know about the free plan.** The instance sleeps after 15
minutes of inactivity and takes 30–50 seconds to wake, so warn anyone you send
the link to. And it has 512 MB of RAM, which ChromaDB and onnxruntime use a
substantial share of. If the service is killed for running out of memory, see
the fallback below.

### If Render kills it for memory

Remove `chromadb>=0.5` from `requirements.txt` and delete the
`RUN python -m jobpilot.cli index` line from the `Dockerfile`. Retrieval then
uses the built-in TF-IDF `LexicalStore`, which needs no model download and runs
the whole app in about 50 MB.

This is a real fallback, not a stub — but it is a different similarity measure,
so the demo's scores will not match the numbers in the report, which were
produced with ChromaDB. The shortlist page names the active backend, so a
visitor can see which one they are looking at.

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
