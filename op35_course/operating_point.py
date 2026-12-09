"""Choose a validation operating point and evaluate fixed decisions."""

import numpy as np
from sklearn.metrics import precision_recall_curve


def _aligned_scores(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    if (
        labels.ndim != 1
        or not labels.size
        or probabilities.shape != labels.shape
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError(
            "Aligned binary labels and finite probabilities in [0, 1] are required"
        )
    return labels.astype(bool), probabilities


def select_validation_threshold(labels, probabilities, minimum_sensitivity=0.8):
    """Return the highest validation threshold achieving the target sensitivity."""
    labels, probabilities = _aligned_scores(labels, probabilities)
    if not 0 < minimum_sensitivity <= 1 or labels.all() or not labels.any():
        raise ValueError(
            "Both validation classes and a sensitivity target in (0, 1] are required"
        )
    _, recall, thresholds = precision_recall_curve(labels, probabilities)
    return float(thresholds[np.flatnonzero(recall[:-1] >= minimum_sensitivity)[-1]])


def confusion_counts(labels, probabilities, threshold):
    """Count visits using an already selected threshold and inclusive ties."""
    labels, probabilities = _aligned_scores(labels, probabilities)
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a threshold in [0, 1]")
    flagged = probabilities >= threshold
    return {
        "true_positive": int(np.count_nonzero(flagged & labels)),
        "false_positive": int(np.count_nonzero(flagged & ~labels)),
        "true_negative": int(np.count_nonzero(~flagged & ~labels)),
        "false_negative": int(np.count_nonzero(~flagged & labels)),
    }


def threshold_metrics(y, probability, threshold):
    if not len(y) or threshold is None:
        return dict(f2=None, precision=None, recall=None, threshold=threshold)
    positive = probability >= threshold
    tp = int(np.sum(y[positive]))
    fp = int(positive.sum()) - tp
    fn = int(np.sum(y)) - tp
    return dict(
        f2=5 * tp / (5 * tp + fp + 4 * fn) if 5 * tp + fp + 4 * fn else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        threshold=threshold,
        predicted_positive_fraction=float(positive.mean()),
    )


def validation_f2_rule(y, probability):
    if not len(y) or len(np.unique(y)) < 2:
        return {
            "threshold": None,
            "status": "unsupported: validation needs both classes",
        }
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f2 = np.divide(
        5 * precision[:-1] * recall[:-1],
        4 * precision[:-1] + recall[:-1],
        out=np.zeros(len(thresholds)),
        where=(4 * precision[:-1] + recall[:-1]) > 0,
    )
    best = np.flatnonzero(np.isclose(f2, f2.max(), atol=1e-12, rtol=0))[-1]
    return dict(
        threshold=float(thresholds[best]),
        status="Validation-only maximum F2; largest threshold breaks ties",
        interpretation="Descriptive preference, not clinical harm ratio or deployment policy",
        apparent_validation=threshold_metrics(y, probability, float(thresholds[best])),
    )
