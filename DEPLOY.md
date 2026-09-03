# Deploying the demo

The container runs with no API key, so the public demo uses the deterministic
offline generator: reproducible, free, and unable to call out to a model.

## Hugging Face Spaces (free, permanent URL)

1. Sign in at [huggingface.co](https://huggingface.co) and click **New Space**.
2. Name it `jobpilot`, choose **Docker** as the SDK, and set visibility to **Public**.
3. Add this frontmatter to the top of the Space's own `README.md` (Spaces reads it
   for configuration; it does not affect this repository):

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

4. Push this repository to the Space remote:

   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/jobpilot
   git push space main
   ```

5. The first build takes a few minutes. The URL is
   `https://huggingface.co/spaces/<your-username>/jobpilot`.

## Render (alternative)

New → Web Service → connect the GitHub repo → Docker environment. The free tier
sleeps after inactivity, so the first request takes about a minute.

## Notes

- Do not set `OPENROUTER_API_KEY` on the deployment. Without it the app runs the
  offline generator, and the `/api/reset` endpoint stays available so visitors can
  replay the demo from the start.
- The container writes the resume index, the SQLite memory database, and prepared
  packages inside itself. That state resets whenever the Space restarts, which is
  the behavior you want for a demo.
