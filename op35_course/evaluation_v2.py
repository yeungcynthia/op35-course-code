"""Visit-level metrics and seed ensemble evaluation."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from op35_course.metrics import binary_metrics
from op35_course.pilot_evaluation import patient_clustered_contrast

DEFAULT_SEEDS = (576, 577, 578)
ROLES = ("validation", "formal_test")
REQUIRED = (
    "visit_id",
    "mrn_key",
    "split_set",
    "model",
    "observed_dashboard_event",
    "probability",
)


def _scope(partition):
    if partition not in ROLES:
        raise ValueError(
            "Explicit validation or formal_test evaluation partition required"
        )


def _validated(frame, partition):
    _scope(partition)
    if not set(REQUIRED).issubset(frame.columns) or frame.empty:
        raise ValueError("Nonempty complete identified prediction frame required")
    result = frame.copy()
    if result[list(REQUIRED)].isna().any().any():
        raise ValueError("Missing prediction identity, labels or probabilities")
    if not result["split_set"].eq(partition).all():
        raise ValueError("Prediction rows disagree with explicit evaluation partition")
    for name in ("visit_id", "mrn_key", "model"):
        result[name] = result[name].astype(str)
        if result[name].eq("").any():
            raise ValueError("Empty prediction identity")
    labels = pd.to_numeric(result["observed_dashboard_event"], errors="raise").to_numpy(
        dtype=float
    )
    probability = pd.to_numeric(result["probability"], errors="raise").to_numpy(
        dtype=float
    )
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary labels required before metric casting")
    if (
        not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Finite probabilities in [0,1] required")
    result["observed_dashboard_event"], result["probability"] = labels, probability
    consistency = result.groupby("visit_id")[
        ["mrn_key", "observed_dashboard_event"]
    ].nunique(dropna=False)
    if consistency.gt(1).any().any():
        raise ValueError("Visit MRN or label differs across models/seeds")
    return result


def aggregate_seed_probabilities(
    predictions, expected_models, partition, expected_seeds=DEFAULT_SEEDS
):
    """Arithmetic mean over exactly three complete votes, never a logit average."""
    models, seeds = tuple(expected_models), tuple(expected_seeds)
    if (
        not models
        or len(set(models)) != len(models)
        or any(not isinstance(name, str) or not name for name in models)
    ):
        raise ValueError("Explicit unique expected model names required")
    if (
        len(seeds) != 3
        or len(set(seeds)) != 3
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
    ):
        raise ValueError("Exactly three distinct integer expected seeds required")
    result = _validated(predictions, partition)
    if "seed" not in result or result["seed"].isna().any():
        raise ValueError("Every prediction requires an expected seed")
    if set(result["seed"]) != set(seeds) or set(result["model"]) != set(models):
        raise ValueError("Unexpected or missing seed/model")
    if result.duplicated(["model", "seed", "visit_id"]).any():
        raise ValueError("Each model/seed/visit must occur exactly once")
    visit_set = set(result["visit_id"])
    for model in models:
        for seed in seeds:
            subset = result.loc[(result["model"] == model) & (result["seed"] == seed)]
            if set(subset["visit_id"]) != visit_set:
                raise ValueError("Incomplete seed votes or mismatched model cohorts")
    parts = []
    ordered_visits = sorted(visit_set)
    for model in models:
        group = result.loc[result["model"] == model].set_index(["visit_id", "seed"])
        index = pd.MultiIndex.from_product(
            [ordered_visits, seeds], names=["visit_id", "seed"]
        )
        votes = group.loc[index]
        first = votes.iloc[::3].reset_index()
        parts.append(
            pd.DataFrame(
                {
                    "visit_id": ordered_visits,
                    "mrn_key": first["mrn_key"].to_numpy(),
                    "split_set": partition,
                    "model": model,
                    "observed_dashboard_event": first[
                        "observed_dashboard_event"
                    ].to_numpy(),
                    "probability": votes["probability"]
                    .to_numpy(dtype=np.float64)
                    .reshape(-1, 3)
                    .mean(axis=1),
                }
            )
        )
    ensemble = pd.concat(parts, ignore_index=True)
    ensemble.attrs["ensemble_contract"] = {
        "expected_models": list(models),
        "expected_seeds": list(seeds),
        "partition": partition,
        "visits_per_model": len(visit_set),
        "aggregation": "arithmetic mean of probabilities",
    }
    return ensemble


def _ensemble(frame, partition):
    result = _validated(frame, partition)
    contract = frame.attrs.get("ensemble_contract", {})
    if (
        contract.get("partition") != partition
        or contract.get("aggregation") != "arithmetic mean of probabilities"
    ):
        raise ValueError("Complete three-seed ensemble contract required")
    if len(set(contract.get("expected_seeds", []))) != 3:
        raise ValueError("Complete three-seed ensemble contract required")
    if result.duplicated(["model", "visit_id"]).any():
        raise ValueError("Duplicate ensemble model/visit")
    if set(result["model"]) != set(contract.get("expected_models", [])):
        raise ValueError("Ensemble model set changed")
    cohorts = [set(group["visit_id"]) for _, group in result.groupby("model")]
    if any(
        cohort != cohorts[0] or len(cohort) != contract.get("visits_per_model")
        for cohort in cohorts
    ):
        raise ValueError("Ensemble cohort changed")
    return result, contract


def ensemble_f2_contract(ensemble, partition):
    """Select on averaged validation probabilities, never average seed thresholds."""
    if partition != "validation":
        raise ValueError("F2 threshold selection is validation-only")
    from op35_course.operating_point import validation_f2_rule

    validated, contract = _ensemble(ensemble, partition)
    return {
        "selection_partition": "validation",
        "ensemble_contract": contract,
        "selection": "Maximum F2 of averaged validation probabilities; largest threshold breaks ties",
        "clinical_interpretation": "Descriptive preference, not a clinical harm ratio or alert policy",
        "models": {
            name: validation_f2_rule(
                group["observed_dashboard_event"].to_numpy(),
                group["probability"].to_numpy(),
            )
            for name, group in validated.groupby("model")
        },
    }


def probability_metrics_v2(labels, probability, log_loss_epsilon=1e-7):
    """Validate labels before legacy casts and report explicitly clipped log loss."""
    y, p = np.asarray(labels, dtype=float), np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("Nonempty aligned one-dimensional metric arrays required")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary labels required before legacy metric casting")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Finite probabilities in [0,1] required")
    if not 0 < log_loss_epsilon < 0.5:
        raise ValueError("Explicit log-loss clipping epsilon in (0,.5) required")
    if not len(y):
        return {
            "n": 0,
            "events": 0,
            "log_loss": None,
            "class_status": "empty partition: metrics unsupported",
            "log_loss_clipping": {
                "epsilon": log_loss_epsilon,
                "clipped_predictions": 0,
            },
        }
    result = binary_metrics(y, p)
    clipped = np.clip(p, log_loss_epsilon, 1 - log_loss_epsilon)
    result["log_loss"] = float(log_loss(y, clipped, labels=[0, 1]))
    result["log_loss_clipping"] = {
        "epsilon": log_loss_epsilon,
        "clipped_predictions": int(np.count_nonzero(clipped != p)),
        "other_metrics": "Original probabilities retained",
    }
    result["calibration_method"] = (
        "Legacy joint logistic intercept/slope diagnostic; logit clips at 1e-6; original probabilities in bins"
    )
    result["class_status"] = (
        "both classes observed"
        if len(np.unique(y)) == 2
        else "one class: AUROC/AP/calibration unsupported"
    )
    return result


def paired_bootstrap_v2(
    predictions,
    partition,
    primary_metric,
    model_a="gru",
    model_b="summary_mlp",
    replicates=300,
    seed=576,
    confidence=0.95,
):
    """Reuse paired patient multiplicities, preserving actual role and metric choice."""
    if primary_metric not in ("auroc", "average_precision"):
        raise ValueError("Caller must explicitly choose auroc or average_precision")
    validated = _validated(predictions, partition)
    if validated.duplicated(["model", "visit_id"]).any():
        raise ValueError(
            "Exactly one prediction per model/visit required; filter seeds or aggregate first"
        )
    contract = predictions.attrs.get("ensemble_contract")
    if contract is not None:
        validated, contract = _ensemble(predictions, partition)
    mapped = validated.copy()
    mapped["split_set"] = "test"  # Internal legacy adapter only, never an input query.
    result = patient_clustered_contrast(
        mapped,
        replicates=replicates,
        seed=seed,
        model_a=model_a,
        model_b=model_b,
        confidence=confidence,
    )
    result["primary_metric"] = primary_metric
    result["primary_descriptive_contrast"] = (
        model_a + " minus " + model_b + " in " + primary_metric
    )
    result["evaluation_partition"] = partition
    result["class_status"] = (
        "both classes observed"
        if validated["observed_dashboard_event"].nunique() == 2
        else "one class: discrimination contrasts unsupported"
    )
    if contract is not None:
        result["ensemble_contract"] = contract
    result["selection_caveat"] = (
        "Validation also supports development selection; not untouched test"
        if partition == "validation"
        else "Fixed checkpoints/ensemble/thresholds required before test; helper performs no selection"
    )
    return result


def paired_ensemble_bootstrap_v2(ensemble, partition, primary_metric, **kwargs):
    """Ensemble-only facade; generic per-seed evaluation uses paired_bootstrap_v2."""
    _ensemble(ensemble, partition)
    return paired_bootstrap_v2(ensemble, partition, primary_metric, **kwargs)
