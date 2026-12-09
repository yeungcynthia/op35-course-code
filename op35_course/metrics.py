"""Binary probability metrics and diagnostic calibration."""

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def binary_metrics(y, probability):
    """Calibration slope/intercept are evaluation diagnostics, never applied to test."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    if len(y) == 0:
        return {"n": 0, "events": 0}
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities")
    both = len(np.unique(y)) == 2
    output = dict(
        n=int(len(y)),
        events=int(y.sum()),
        prevalence=float(y.mean()),
        average_precision=float(average_precision_score(y, p)) if both else None,
        auroc=float(roc_auc_score(y, p)) if both else None,
        brier=float(brier_score_loss(y, p)),
        calibration_intercept=None,
        calibration_slope=None,
        calibration_bins=[],
    )
    if both:
        logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))[:, None]
        # Unpenalized logistic recalibration evaluated diagnostically.
        with warnings.catch_warnings():
            # scikit-learn 1.8 warns about C after using it to select no penalty.
            warnings.filterwarnings(
                "ignore",
                message="Setting penalty=None will ignore the C and l1_ratio parameters",
                category=UserWarning,
                module=r"sklearn\.linear_model\._logistic",
            )
            calibration = LogisticRegression(
                C=np.inf, l1_ratio=0, solver="lbfgs", max_iter=300
            ).fit(logit, y)
        output["calibration_intercept"] = float(calibration.intercept_[0])
        output["calibration_slope"] = float(calibration.coef_[0, 0])
    for low in np.linspace(0, 0.9, 10):
        selected = (p >= low) & (p < low + 0.1 if low < 0.9 else p <= 1)
        if selected.any():
            output["calibration_bins"].append(
                dict(
                    lower=float(low),
                    n=int(selected.sum()),
                    predicted=float(p[selected].mean()),
                    observed=float(y[selected].mean()),
                )
            )
    return output
