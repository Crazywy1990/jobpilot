# JobPilot demo image.
#
# No API key is baked in, so the container runs the deterministic offline
# generator: the demo is reproducible, costs nothing, and cannot call out.
FROM python:3.11-slim

# HOME is what matters here. ChromaDB ignores HF_HOME and hardcodes its model
# cache to Path.home()/".cache"/"chroma", so pointing HOME at /app is what puts
# the downloaded embedding model somewhere the runtime user can read.
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HOME=/app \
    HF_HOME=/app/.cache/hf \
    JOBPILOT_DEMO=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml ./
COPY data ./data
COPY src ./src

# Build the index during the image build, so the embedding model is downloaded
# into the image rather than on a visitor's first request.
#
# The second line is the point: retrieval falls back to TF-IDF when the model
# cannot load, which is correct at runtime but would quietly give the demo
# different scores from the ones in the report. Fail the build instead.
RUN python -m jobpilot.cli index && \
    if [ "$(cat data/cache/index/backend.txt)" != "chromadb" ]; then \
      echo "BUILD FAILED: retrieval fell back to $(cat data/cache/index/backend.txt)" >&2; \
      exit 1; \
    fi

# The app writes the index, the SQLite memory database, and prepared packages,
# and the host may run the container as a non-root user.
RUN mkdir -p applications data/cache .cache && \
    chmod -R 777 /app/applications /app/data /app/.cache

# Render sets $PORT; Hugging Face Spaces expects 7860.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn jobpilot.web:app --host 0.0.0.0 --port ${PORT:-7860}"]
