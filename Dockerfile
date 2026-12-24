# Damage classifier: the API, and (with another command) the nightly retraining job.
# On Azure the image is built in the cloud by deploy/azure.sh; locally:
#   docker build -t damage-classifier .
#   docker run -p 8000:8000 --env-file .env -v ./models:/app/models damage-classifier

FROM python:3.12-slim

WORKDIR /app

# CPU-only torch: the full (GPU) build is several GB larger, and the service runs on CPU.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Download the image model into the image, so a new container doesn't wait for Hugging Face.
# Must be the image model the trained classifier was built on.
ARG EMBEDDING_MODEL=google/siglip2-base-patch16-224
ENV HF_HOME=/app/huggingface
RUN python -c "from transformers import AutoImageProcessor, AutoModel; \
    AutoImageProcessor.from_pretrained('$EMBEDDING_MODEL'); AutoModel.from_pretrained('$EMBEDDING_MODEL')"

# Trained classifiers are not in the image: they live in MODELS_DIR (on Azure a file share),
# so the nightly job can add new ones without rebuilding the image.

EXPOSE 8000

# One worker: each worker loads its own copy of the image model (~1.5 GB of memory).
CMD ["uvicorn", "damage_classifier.main:app", "--host", "0.0.0.0", "--port", "8000"]
