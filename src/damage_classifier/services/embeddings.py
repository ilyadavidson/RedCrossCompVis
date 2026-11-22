"""Turn every photo of a dataset into an embedding, and cache the result on disk.

Embedding thousands of photos takes minutes; training on the embeddings takes seconds.
So embeddings are computed once per dataset and image model, then reused.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from damage_classifier.adapters.image_embedder import ImageEmbedder

BATCH_SIZE = 32


def embed_photos(labels: pd.DataFrame, data_dir: Path, embedding_model: str) -> np.ndarray:
    """One embedding per row of labels, in the same order."""
    cache_path = embeddings_path(data_dir, embedding_model)
    image_paths = labels["image_path"].tolist()

    # Reuse the cache, but only if it holds exactly these photos in this order.
    if cache_path.exists():
        cached = np.load(cache_path)
        if list(cached["image_path"]) == image_paths:
            return cached["embedding"]

    embeddings = compute_embeddings(image_paths, ImageEmbedder(embedding_model))
    cache_path.parent.mkdir(exist_ok=True)
    np.savez(cache_path, image_path=np.array(image_paths), embedding=embeddings)
    return embeddings


def compute_embeddings(image_paths: list[str], embedder: ImageEmbedder) -> np.ndarray:
    batches = []
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start : start + BATCH_SIZE]
        batch_photos = [Path(path).read_bytes() for path in batch_paths]
        batches.append(embedder.embed(batch_photos))
        print(f"  embedded {start + len(batch_paths)} / {len(image_paths)}", end="\r")
    print()
    return np.concatenate(batches)


def embeddings_path(data_dir: Path, embedding_model: str) -> Path:
    # "facebook/dinov2-base" -> "facebook--dinov2-base.npz" (a "/" can't be in a file name).
    return data_dir / "embeddings" / f"{embedding_model.replace('/', '--')}.npz"
