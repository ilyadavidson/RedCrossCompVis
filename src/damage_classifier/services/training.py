import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression


def train_classifier(embeddings: np.ndarray, is_damaged: np.ndarray) -> CalibratedClassifierCV:
    """Train a calibrated logistic regression on photo embeddings.

    Training takes seconds, because the heavy image model has already turned each photo
    into an embedding.
    """
    # class_weight="balanced": damaged photos usually far outnumber undamaged ones.
    logistic_regression = LogisticRegression(max_iter=2000, class_weight="balanced")

    # Calibration makes a score of 0.8 mean "about 80% chance of damage".
    # Sigmoid (Platt) calibration is more stable than isotonic on a few thousand photos.
    classifier = CalibratedClassifierCV(logistic_regression, method="sigmoid", cv=5)
    classifier.fit(embeddings, is_damaged)
    return classifier
