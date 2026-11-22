"""Compute an embedding for every photo in a labels.csv file.

Run this once per dataset and model; training and evaluation then reuse the saved embeddings,
so experimenting with the classifier takes seconds instead of re-running the image model.

Usage:  .venv/bin/python scripts/compute_embeddings.py data/crisismmd facebook/dinov2-base
Output: data/crisismmd/embeddings/facebook--dinov2-base.npz, with the image paths and their
        embeddings in the same order as labels.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from damage_classifier.adapters.image_embedder import ImageEmbedder

BATCH_SIZE = 32


def embeddings_path(data_dir: Path, model_name: str) -> Path:
    # "facebook/dinov2-base" -> "facebook--dinov2-base.npz" (a "/" can't be in a file name).
    return data_dir / "embeddings" / f"{model_name.replace('/', '--')}.npz"


def main(data_dir: Path, model_name: str) -> None:
    labels = pd.read_csv(data_dir / "labels.csv")
    image_paths = labels["image_path"].tolist()
    embedder = ImageEmbedder(model_name)
    print(f"Embedding {len(image_paths)} photos with {embedder.name} on {embedder.device}")

    batches = []
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start : start + BATCH_SIZE]
        batch_images = [Path(path).read_bytes() for path in batch_paths]
        batches.append(embedder.embed(batch_images))
        print(f"  {start + len(batch_paths)} / {len(image_paths)}", end="\r")

    embeddings = np.concatenate(batches)
    out_path = embeddings_path(data_dir, model_name)
    out_path.parent.mkdir(exist_ok=True)
    np.savez(out_path, image_path=np.array(image_paths), embedding=embeddings)
    print(f"\nSaved {embeddings.shape} to {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
