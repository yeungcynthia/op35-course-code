"""Conventional estimators for the latest-state benchmark."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def latest_state_benchmarks(seed=576):
    """Build unfitted classifiers for a common latest-state matrix."""
    return {
        "logistic_regression": LogisticRegression(max_iter=500, random_state=seed),
        "histogram_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_leaf_nodes=15,
            l2_regularization=1,
            early_stopping=False,
            random_state=seed,
        ),
    }
