# Damage classifier API.
# Build:  docker build -t damage-classifier .
# Run:    docker run -p 8000:8000 --env-file .env damage-classifier

FROM python:3.12-slim

WORKDIR /app

# CPU-only torch: the full (GPU) build is several GB larger, and the service runs on CPU.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# The trained classifier(s). The image model itself (e.g. SigLIP 2) is downloaded from
# Hugging Face on first start.
COPY models ./models

EXPOSE 8000

# One worker: each worker loads its own copy of the image model (~1.5 GB of memory).
CMD ["uvicorn", "damage_classifier.main:app", "--host", "0.0.0.0", "--port", "8000"]
