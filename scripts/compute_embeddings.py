"""Compute an embedding for every photo in a labels.csv file.

Run this once per dataset and model; training and evaluation then reuse the saved embeddings,
so experimenting with the classifier takes seconds instead of re-running DINOv2.

Usage:  .venv/bin/python scripts/compute_embeddings.py data/crisismmd/labels.csv
Output: embeddings.npz next to labels.csv, with the image paths and their embeddings
        in the same order.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from damage_classifier.adapters.dinov2_embedder import Dinov2Embedder

BATCH_SIZE = 32


def main(labels_path: Path) -> None:
    labels = pd.read_csv(labels_path)
    image_paths = labels["image_path"].tolist()
    embedder = Dinov2Embedder()
    print(f"Embedding {len(image_paths)} photos with {embedder.name} on {embedder.device}")

    batches = []
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start : start + BATCH_SIZE]
        batch_images = [Path(path).read_bytes() for path in batch_paths]
        batches.append(embedder.embed(batch_images))
        print(f"  {start + len(batch_paths)} / {len(image_paths)}", end="\r")

    embeddings = np.concatenate(batches)
    out_path = labels_path.parent / "embeddings.npz"
    np.savez(out_path, image_path=np.array(image_paths), embedding=embeddings)
    print(f"\nSaved {embeddings.shape} to {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
