"""Linear-probe worker of eval-v2 Part B (``scripts/eval_v2/lift_v2.py``): one outer training fold, C chosen by inner
stratified CV on macro-F1, out-of-fold class probabilities on the test fold."""
from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

C_GRID = (0.01, 0.1, 1.0, 10.0)
INNER_FOLDS = 3
PCA_DIM = 256


class PerModalityPCA(BaseEstimator, TransformerMixin):
    """The early fusion of ``embedding_projections.concatenate_fusion`` fitted on the training rows only: per
    modality (a column slice) PCA to at most ``pca_dim`` components, L2, concatenation, L2."""

    def __init__(self, slices=(), pca_dim=PCA_DIM, seed=0):
        self.slices = slices
        self.pca_dim = pca_dim
        self.seed = seed

    def fit(self, X, y=None):
        self.pcas_ = [PCA(n_components=min(self.pca_dim, X.shape[0] - 1, b - a), random_state=self.seed)
                      .fit(X[:, a:b]) for a, b in self.slices]
        return self

    def transform(self, X):
        parts = [normalize(p.transform(X[:, a:b]), norm="l2") for p, (a, b) in zip(self.pcas_, self.slices)]
        return normalize(np.hstack(parts), norm="l2").astype(np.float32)


def probe_task(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, repeat: int,
               slices: Tuple[Tuple[int, int], ...], seed: int) -> Tuple[np.ndarray, float, int]:
    """``(test-fold probabilities, chosen C, number of ConvergenceWarnings)``."""
    steps = [("pca", PerModalityPCA(slices=slices, seed=seed))] if slices else []
    steps += [("scale", StandardScaler()), ("lr", LogisticRegression(solver="lbfgs", max_iter=2000))]
    gs = GridSearchCV(Pipeline(steps), {"lr__C": list(C_GRID)}, scoring="f1_macro", n_jobs=1, refit=True,
                      cv=StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=repeat))
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        gs.fit(X[train], y[train])
        proba = gs.predict_proba(X[test])
    n_conv = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))
    return proba.astype(np.float64), float(gs.best_params_["lr__C"]), n_conv
