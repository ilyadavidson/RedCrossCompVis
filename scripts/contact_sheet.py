"""Make one image per label value with a grid of random photos, to eyeball label quality.

Usage:  .venv/bin/python scripts/contact_sheet.py data/crisismmd severity
        (the second argument is the labels.csv column to group by, e.g. label or severity)
Output: data/crisismmd/contact_sheets/<column>_<value>.jpg
"""

import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

PHOTOS_PER_SHEET = 20
COLUMNS = 5
TILE_SIZE = 256


def make_sheet(image_paths: list[str]) -> Image.Image:
    rows = -(-len(image_paths) // COLUMNS)  # round up
    sheet = Image.new("RGB", (COLUMNS * TILE_SIZE, rows * TILE_SIZE), "white")

    for i, path in enumerate(image_paths):
        photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        # Crop to a square and shrink, so every tile has the same size.
        tile = ImageOps.fit(photo, (TILE_SIZE, TILE_SIZE))
        x = (i % COLUMNS) * TILE_SIZE
        y = (i // COLUMNS) * TILE_SIZE
        sheet.paste(tile, (x, y))

    return sheet


def main(data_dir: Path, column: str) -> None:
    labels = pd.read_csv(data_dir / "labels.csv")
    out_dir = data_dir / "contact_sheets"
    out_dir.mkdir(exist_ok=True)

    for value, group in labels.groupby(column):
        # A fixed random_state gives the same sample every run, so sheets can be discussed.
        sample = group.sample(min(PHOTOS_PER_SHEET, len(group)), random_state=0)
        out_path = out_dir / f"{column}_{value}.jpg"
        make_sheet(sample["image_path"].tolist()).save(out_path, quality=85)
        print(f"{out_path}  ({len(group)} photos in total)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
