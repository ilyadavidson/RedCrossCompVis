"""Labelled photo datasets in our standard format.

A dataset is a folder with a labels.csv that has one row per photo:
    image_path  path to the photo
    label       damaged / not_damaged
    group       disaster event or region, used to test on events the model hasn't seen
"""

from pathlib import Path

import numpy as np
import pandas as pd

from damage_classifier.services.training import is_fixed_test


def load_labels(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "labels.csv")


def is_damaged(labels: pd.DataFrame) -> np.ndarray:
    return (labels["label"] == "damaged").to_numpy()


def fixed_test_rows(labels: pd.DataFrame) -> np.ndarray:
    """True for the photos in the fixed test set (1 in 5), which are never used for training."""
    return labels["image_path"].map(is_fixed_test).to_numpy()
