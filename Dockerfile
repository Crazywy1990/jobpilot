# JobPilot demo image.
#
# Built for Hugging Face Spaces (Docker SDK), which serves on port 7860.
# No API key is baked in, so the container runs the deterministic offline
# generator: the demo is reproducible, costs nothing, and cannot call out.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/tmp/hf \
    SENTENCE_TRANSFORMERS_HOME=/tmp/hf \
    JOBPILOT_DEMO=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml ./
COPY data ./data
COPY src ./src

# Spaces runs as a non-root user; the app writes the index, the SQLite
# memory database, and prepared packages, so those paths must be writable.
RUN mkdir -p applications data/cache && chmod -R 777 /app/applications /app/data /tmp

EXPOSE 7860
CMD ["uvicorn", "jobpilot.web:app", "--host", "0.0.0.0", "--port", "7860"]
