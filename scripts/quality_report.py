"""Run the quality check on every photo in a dataset, to tune the limits and find duplicates.

Usage:  .venv/bin/python scripts/quality_report.py data/crisismmd
Output: - quality.csv with the metrics and flag per photo
        - contact sheets of the 20 worst photos per metric (contact_sheets/worst_<metric>.jpg)
        - a summary of flags and duplicates printed to the screen
"""

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from contact_sheet import make_sheet

from damage_classifier.adapters.image_embedder import open_photo
from damage_classifier.services.quality_check import QualityLimits, judge, measure, perceptual_hash

# For each metric: is a low value bad (True) or a high value bad (False)?
LOW_IS_BAD = {
    "short_side": True,
    "blur": True,
    "contrast": True,
    "dark_fraction": False,
    "bright_fraction": False,
}
MAX_HASH_DISTANCE = 4  # hashes this close are treated as the same photo


def find_duplicates(hashes: list[int]) -> list[tuple[int, int]]:
    """Return pairs of row numbers whose photos are (nearly) identical."""
    as_array = np.array(hashes, dtype=np.uint64)
    # Number of differing bits between every pair of hashes.
    distances = np.bitwise_count(as_array[:, None] ^ as_array[None, :])
    rows_a, rows_b = np.nonzero(distances <= MAX_HASH_DISTANCE)
    # Keep each pair once, and skip each photo compared with itself.
    return [(a, b) for a, b in zip(rows_a, rows_b, strict=True) if a < b]


def main(data_dir: Path) -> None:
    labels = pd.read_csv(data_dir / "labels.csv")
    limits = QualityLimits()

    rows = []
    hashes = []
    for path in labels["image_path"]:
        photo = open_photo(Path(path).read_bytes())
        metrics = measure(photo)
        rows.append({**asdict(metrics), "flag": judge(metrics, limits).value})
        hashes.append(int(str(perceptual_hash(photo)), 16))

    quality = pd.concat([labels, pd.DataFrame(rows)], axis=1)
    quality.to_csv(data_dir / "quality.csv", index=False)

    print("Metric distribution (percentiles):")
    print(quality[list(LOW_IS_BAD)].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).round(2))

    print(f"\nFlags with the current limits {limits}:")
    print(quality["flag"].value_counts().to_string())

    sheet_dir = data_dir / "contact_sheets"
    sheet_dir.mkdir(exist_ok=True)
    for metric, low_is_bad in LOW_IS_BAD.items():
        worst = quality.sort_values(metric, ascending=low_is_bad).head(20)
        make_sheet(worst["image_path"].tolist()).save(sheet_dir / f"worst_{metric}.jpg")
    print(f"\nWorst 20 photos per metric saved in {sheet_dir}")

    duplicates = find_duplicates(hashes)
    print(f"\n{len(duplicates)} pairs of (nearly) identical photos")
    for a, b in duplicates[:10]:
        print(f"  {labels.image_path[a]}  ({labels.label[a]})")
        print(f"  {labels.image_path[b]}  ({labels.label[b]})\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
