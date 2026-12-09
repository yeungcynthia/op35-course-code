"""Paired patient-cluster bootstrap for fixed model predictions."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _weighted_scores(y, probability, weights):
    positive = float(np.dot(y, weights))
    negative = float(np.dot(1 - y, weights))
    both = positive > 0 and negative > 0
    return dict(
        average_precision=float(
            average_precision_score(y, probability, sample_weight=weights)
        )
        if both
        else None,
        auroc=float(roc_auc_score(y, probability, sample_weight=weights))
        if both
        else None,
        brier=float(np.average((probability - y) ** 2, weights=weights)),
    )


def patient_clustered_contrast(
    predictions,
    replicates=300,
    seed=576,
    model_a="gru",
    model_b="summary_mlp",
    confidence=0.95,
):
    """Compare prespecified models using shared patient multiplicity weights.

    Each bootstrap samples N patients with replacement and retains all their
    visits. Integer multiplicities weight every visit from that patient. Visits
    remain the unit of the prediction metrics, so patients with more visits
    contribute more visits; clustering changes uncertainty, not the estimand.
    """
    required = {
        "visit_id",
        "mrn_key",
        "split_set",
        "model",
        "observed_dashboard_event",
        "probability",
    }
    if not required.issubset(predictions.columns):
        raise ValueError("Missing prediction columns")
    if not 0 < confidence < 1 or replicates < 1:
        raise ValueError("Invalid bootstrap settings")
    test = predictions.loc[predictions["split_set"] == "test", sorted(required)].copy()
    if test.empty or test[["visit_id", "mrn_key", "model"]].isna().any().any():
        raise ValueError("Nonempty, identified test predictions required")
    test["visit_id"] = test["visit_id"].astype(str)
    test["mrn_key"] = test["mrn_key"].astype(str)
    if test.duplicated(["model", "visit_id"]).any():
        raise ValueError("Duplicate model/visit predictions")
    groups = {
        name: group.set_index("visit_id").sort_index()
        for name, group in test.groupby("model")
    }
    if model_a == model_b or model_a not in groups or model_b not in groups:
        raise ValueError("Two distinct prespecified models required")
    reference = groups[model_a]
    for name, group in groups.items():
        if not group.index.equals(reference.index):
            raise ValueError("All models must have identical test visit sets")
        if not np.array_equal(
            group["mrn_key"], reference["mrn_key"]
        ) or not np.array_equal(
            group["observed_dashboard_event"], reference["observed_dashboard_event"]
        ):
            raise ValueError("Model visit identities or labels disagree")
        probability = group["probability"].to_numpy(dtype=float)
        if (
            not np.isfinite(probability).all()
            or ((probability < 0) | (probability > 1)).any()
        ):
            raise ValueError("Invalid test probabilities")
    y = reference["observed_dashboard_event"].to_numpy(dtype=float)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary observed labels required")
    patients, patient_codes = np.unique(
        reference["mrn_key"].to_numpy(), return_inverse=True
    )
    if len(patients) < 2:
        raise ValueError("At least two patient clusters required")
    probability_a = reference["probability"].to_numpy(dtype=float)
    probability_b = groups[model_b]["probability"].to_numpy(dtype=float)
    unit_weights = np.ones(len(y), dtype=int)
    point_a = _weighted_scores(y, probability_a, unit_weights)
    point_b = _weighted_scores(y, probability_b, unit_weights)
    draws = {metric: [] for metric in point_a}
    degenerate = 0
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        multiplicity = rng.multinomial(
            len(patients), np.full(len(patients), 1 / len(patients))
        )
        weights = multiplicity[patient_codes]
        if np.dot(y, weights) == 0 or np.dot(1 - y, weights) == 0:
            degenerate += 1
            continue
        a = _weighted_scores(y, probability_a, weights)
        b = _weighted_scores(y, probability_b, weights)
        for metric in draws:
            draws[metric].append(a[metric] - b[metric])
    alpha = (1 - confidence) / 2
    contrasts = {}
    for metric, values in draws.items():
        point = (
            point_a[metric] - point_b[metric]
            if point_a[metric] is not None and point_b[metric] is not None
            else None
        )
        lower, upper = (
            np.quantile(values, [alpha, 1 - alpha]).tolist() if values else (None, None)
        )
        contrasts[metric] = dict(
            estimate=point, lower=lower, upper=upper, valid_replicates=len(values)
        )
    return dict(
        primary_descriptive_contrast=model_a
        + " minus "
        + model_b
        + " in average precision",
        model_a=model_a,
        model_b=model_b,
        point_scores={model_a: point_a, model_b: point_b},
        differences=contrasts,
        patients=int(len(patients)),
        visits=int(len(y)),
        events=int(y.sum()),
        replicates=replicates,
        seed=seed,
        confidence=confidence,
        degenerate_replicates=degenerate,
        method="Paired patient-cluster multinomial bootstrap; percentile intervals; same integer visit weights across models",
        direction="Positive AP/AUROC difference favors model_a; negative Brier difference favors model_a",
        limitations=[
            "Conditional on observed-dashboard labels and fixed trained models",
            "Does not remedy outcome-capture bias or assess clinical utility",
            "Prespecified descriptive contrast; no test-based model selection",
        ],
    )
