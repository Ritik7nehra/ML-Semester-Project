"""A simple baseline that reads the text: the nearest class centroid.

The majority-class control (``control.py``) ignores the review, so it scores 0.5
on every test and says nothing about how a model degrades when words are removed.
This baseline is the smallest model that does use the words:

1. Turn every training review into the shared TF-IDF vector (see ``features.py``).
2. Average the vectors of the negative reviews and, separately, of the positive
   reviews. Each average is a *centroid*, a "typical" review of that class.
3. Label a new review with the class whose centroid is closer (Euclidean distance).

It has no hyperparameters and no randomness, so it needs no tuning budget and the
seed does not change its predictions.

scikit-learn's own ``NearestCentroid`` converts the sparse TF-IDF matrix to a dense
one first (about 20,000 reviews x 50,000 words x 8 bytes = 8 GB), so this module
computes the same distances on the sparse matrix. A test checks that both give the
same predictions.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from ..features import REFERENCE_FEATURES, FeatureConfig, build_vectorizer


class SparseNearestCentroid(ClassifierMixin, BaseEstimator):
    """Nearest class centroid for sparse input, without densifying it."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack(
            [
                np.asarray(X[y == label].mean(axis=0)).ravel()
                for label in self.classes_
            ]
        )
        self.squared_norms_ = (self.centroids_**2).sum(axis=1)
        return self

    def predict(self, X):
        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2. The first term is the same for
        # both centroids, so it cannot change which one is closer and is dropped.
        distances = self.squared_norms_[None, :] - 2.0 * np.asarray(
            X @ self.centroids_.T
        )
        return self.classes_[np.argmin(distances, axis=1)]


def fit_model(
    training_data: pd.DataFrame,
    features: FeatureConfig = REFERENCE_FEATURES,
) -> Pipeline:
    """Fit the vectorizer and the centroids on the training reviews."""
    pipeline = Pipeline(
        [
            ("features", build_vectorizer(features, weighting="tfidf")),
            ("centroid", SparseNearestCentroid()),
        ]
    )
    pipeline.fit(training_data["text"], training_data["label"].to_numpy())
    return pipeline


def run_model(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
) -> np.ndarray:
    del seed  # deterministic: the same training reviews give the same centroids
    return fit_model(training_data, features).predict(evaluation_data["text"])
