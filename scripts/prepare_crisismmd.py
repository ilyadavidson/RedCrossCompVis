"""Download the CrisisMMD damage photos and write them in our standard label format.

CrisisMMD (QCRI, CC BY-NC-SA 4.0) is a public stand-in until the Madagascar data arrives.
It has ~3,500 social-media photos from 7 disasters, labelled by damage severity.

Output: data/crisismmd/labels.csv with one row per photo:
    image_path  local path to the photo
    label       damaged / not_damaged  (severe + mild damage count as damaged)
    severity    original CrisisMMD label
    group       disaster event, used to split train/test by event

Usage:  .venv/bin/python scripts/prepare_crisismmd.py
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

HF_URL = "https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/main"
OUT_DIR = Path("data/crisismmd")

LABEL_MAP = {
    "severe_damage": "damaged",
    "mild_damage": "damaged",
    "little_or_no_damage": "not_damaged",
}


def download(client: httpx.Client, url: str, path: Path) -> None:
    if path.exists():
        return

    # Hugging Face rate-limits anonymous downloads (HTTP 429). Wait a minute and try again.
    response = client.get(url)
    while response.status_code == 429:
        time.sleep(60)
        response = client.get(url)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)


def main() -> None:
    client = httpx.Client(timeout=60, follow_redirects=True)

    # 1. The label files: CrisisMMD ships its own train/dev/test split, but we only
    #    use the labels; we make our own split by event later.
    rows = []
    for split in ["train", "dev", "test"]:
        path = OUT_DIR / f"{split}.json"
        download(client, f"{HF_URL}/damage/{split}.json", path)
        rows += json.loads(path.read_text())
    print(f"{len(rows)} labelled photos")

    # 2. The photos themselves, 4 at a time (more triggers the rate limit sooner).
    def download_photo(row: dict) -> None:
        download(client, f"{HF_URL}/{row['image_path']}", OUT_DIR / row["image_path"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download_photo, rows))
    print("Photos downloaded")

    # 3. Our standard label format.
    labels = pd.DataFrame(
        {
            "image_path": [str(OUT_DIR / row["image_path"]) for row in rows],
            "label": [LABEL_MAP[row["label"]] for row in rows],
            "severity": [row["label"] for row in rows],
            "group": [row["event_name"] for row in rows],
        }
    )
    labels.to_csv(OUT_DIR / "labels.csv", index=False)
    print(labels["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
