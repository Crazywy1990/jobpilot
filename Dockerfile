# JobPilot demo image.
#
# No API key is baked in, so the container runs the deterministic offline
# generator: the demo is reproducible, costs nothing, and cannot call out.
#
# No ChromaDB either. The free host has 512 MB of RAM and loading the
# sentence-transformer model there gets the process killed (exit 137). The
# image ships data/cache/frozen_index.json instead - ChromaDB's own results,
# recorded by scripts/freeze_index.py - and replays them, so the demo agrees
# with the numbers in the report while running in about 50 MB.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HOME=/app \
    JOBPILOT_DEMO=1 \
    JOBPILOT_FROZEN=1

WORKDIR /app

COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY config.yaml ./
COPY data ./data
COPY src ./src
COPY scripts ./scripts

# Build the lexical index now rather than on a visitor's first request. It is
# also what a query answers from if the recording ever turns out to be missing
# one, so it has to exist.
RUN python -m jobpilot.cli index

# Refuse to ship an image that would silently serve different numbers.
RUN python scripts/verify_frozen.py

# The app writes the index, the SQLite memory database, and prepared packages,
# and the host may run the container as a non-root user.
RUN mkdir -p applications data/cache && \
    chmod -R 777 /app/applications /app/data

# Render sets $PORT; Hugging Face Spaces expects 7860.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn jobpilot.web:app --host 0.0.0.0 --port ${PORT:-7860}"]
