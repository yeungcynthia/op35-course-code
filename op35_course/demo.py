"""Run the course methods on seeded synthetic visits, without external data."""

import argparse
import copy
import json
import tempfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from op35_course.daily_encoding_v5 import (
    BIN_MICROSECONDS,
    CONTRACT_VERSION,
    ENCODING,
    FEATURE_NAMES,
    FEATURES,
    WIDTH,
    encode_daily_frame_v5,
    fit_daily_preprocessor_batches_v5,
)
from op35_course.evaluation_v2 import (
    DEFAULT_SEEDS,
    aggregate_seed_probabilities,
    paired_ensemble_bootstrap_v2,
    probability_metrics_v2,
)
from op35_course.neural_models import assert_patient_disjoint, seed_everything
from op35_course.neural_models_v2 import ModelConfigV2, RiskModelV2
from op35_course.operating_point import confusion_counts, select_validation_threshold

MODELS = ("current_mlp", "full_history_mlp", "gru")
MANIFEST = {
    "feature_names": list(FEATURE_NAMES),
    "lookback_days": 60,
    "daily_width": WIDTH,
    "context_numeric": ["synthetic_context"],
    "context_categorical": [],
    "physiology_encoding": ENCODING,
    "physiology_contract_version": CONTRACT_VERSION,
    "preprocessing_contract": "synthetic_example",
}


@dataclass(frozen=True)
class FitSettings:
    max_epochs: int = 15
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    patience: int = 5
    min_delta: float = 0.00001


def synthetic_visits():
    """Generate disjoint groups of patients with two simulated visits each."""
    rng = np.random.default_rng(2026)
    rows = []
    for patient in range(120):
        split = (
            "train" if patient < 48 else "validation" if patient < 84 else "formal_test"
        )
        context = float(rng.normal())
        patient_effect = float(rng.normal())
        for visit in range(2):
            signal = patient_effect + float(rng.normal(scale=0.6))
            label = int(rng.logistic() + signal + 0.35 * context - 0.9 > 0)
            cells = [
                {
                    "day_index": day,
                    "feature_index": feature,
                    "value": float(rng.normal(loc=signal * (feature == 0))),
                    "status": "exact",
                    "collection_offset_us": day * BIN_MICROSECONDS
                    + BIN_MICROSECONDS // 2,
                }
                for day in (1, 21, 39, 59)
                for feature in range(FEATURES)
                if rng.random() < 0.6
            ]
            rows.append(
                {
                    "visit_id": f"synthetic-visit-{patient:03d}-{visit}",
                    "mrn_key": f"synthetic-patient-{patient:03d}",
                    "split_set": split,
                    "daily_cells_json": json.dumps(cells),
                    "cutoff_known": True,
                    "feature_manifest_json": json.dumps(MANIFEST),
                    "institutional_patient_match": True,
                    "preprocessing_contract": "synthetic_example",
                    "synthetic_context": context,
                    "observed_dashboard_event": label,
                }
            )
    return pd.DataFrame(rows)


def make_model(name, context_dim):
    return RiskModelV2(
        ModelConfigV2(
            architecture=name,
            features=FEATURES,
            auxiliary_dim=8 * FEATURES,
            context_dim=context_dim,
            tabular_dim=context_dim + WIDTH,
            trajectory_dim=WIDTH,
            hidden=32,
            context_hidden=16,
            dropout=0.1,
            physiology_encoding=ENCODING,
            mlp_fusion="matched_context",
            dropout_placement="legacy" if name == "tabm" else "matched_branch_outputs",
        )
    )


def _as_batch(arrays, indices):
    return {name: tensor[indices] for name, tensor in arrays.items()}


@torch.no_grad()
def predict(model, arrays, indices):
    model.eval()
    return model.probabilities(model(_as_batch(arrays, indices))).numpy()


def fit(model, arrays, labels, train, validation, seed, settings):
    """Train on train indices and restore the validation BCE checkpoint."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    rng = np.random.default_rng(seed)
    best_loss, patience_loss, stale, best_weights = float("inf"), float("inf"), 0, None
    for _ in range(settings.max_epochs):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), settings.batch_size):
            indices = order[start : start + settings.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(_as_batch(arrays, indices))
            loss = model.loss(logits, labels[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_logits = model(_as_batch(arrays, validation))
            validation_loss = model.loss(validation_logits, labels[validation]).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_weights = copy.deepcopy(model.state_dict())
        if validation_loss < patience_loss - settings.min_delta:
            patience_loss, stale = validation_loss, 0
        else:
            stale += 1
        if stale >= settings.patience:
            break
    if best_weights is None:
        raise RuntimeError("No finite validation checkpoint was selected")
    model.load_state_dict(best_weights)


def run(settings=FitSettings(), bootstrap_replicates=1000):
    frame = synthetic_visits()
    assert_patient_disjoint(
        frame["mrn_key"], frame["split_set"].replace("formal_test", "test")
    )
    roles = ("train", "validation", "formal_test")
    indices = {role: np.flatnonzero(frame["split_set"] == role) for role in roles}
    train, validation = indices["train"], indices["validation"]
    batches = (
        frame.iloc[train[start : start + 32]] for start in range(0, len(train), 32)
    )
    with tempfile.TemporaryDirectory() as scratch:
        preprocessor, _ = fit_daily_preprocessor_batches_v5(
            batches, MANIFEST, len(train), scratch
        )
    encoded = preprocessor.transform(*encode_daily_frame_v5(frame, MANIFEST))
    arrays = {name: torch.from_numpy(value) for name, value in encoded.items()}
    labels = torch.as_tensor(
        frame["observed_dashboard_event"].to_numpy(), dtype=torch.float32
    )
    prediction_rows = {role: [] for role in roles[1:]}
    for name in MODELS:
        for seed in DEFAULT_SEEDS:
            seed_everything(seed)
            model = make_model(name, arrays["context"].shape[1])
            fit(model, arrays, labels, train, validation, seed, settings)
            for role in prediction_rows:
                selected = indices[role]
                group = frame.iloc[selected][
                    ["visit_id", "mrn_key", "split_set", "observed_dashboard_event"]
                ]
                prediction_rows[role].append(
                    group.assign(
                        model=name,
                        seed=seed,
                        probability=predict(model, arrays, selected),
                    )
                )
    ensembles = {
        role: aggregate_seed_probabilities(pd.concat(predictions), MODELS, role)
        for role, predictions in prediction_rows.items()
    }
    label_column = "observed_dashboard_event"
    thresholds = {
        name: select_validation_threshold(group[label_column], group["probability"])
        for name, group in ensembles["validation"].groupby("model")
    }
    test = ensembles["formal_test"]
    results = {}
    for name, group in test.groupby("model"):
        labels, scores = group[label_column], group["probability"]
        results[name] = {
            "threshold": thresholds[name],
            "average_precision": probability_metrics_v2(labels, scores)[
                "average_precision"
            ],
            **confusion_counts(labels, scores, thresholds[name]),
        }
    contrasts = [
        paired_ensemble_bootstrap_v2(
            test,
            "formal_test",
            "average_precision",
            model_a=model_a,
            model_b=model_b,
            replicates=bootstrap_replicates,
        )
        for model_a, model_b in (
            ("full_history_mlp", "current_mlp"),
            ("gru", "full_history_mlp"),
        )
    ]
    return {"data": "synthetic", "test": results, "paired_contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Use two epochs and 20 bootstrap draws."
    )
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    if arguments.smoke:
        output = run(FitSettings(max_epochs=2), bootstrap_replicates=20)
    else:
        output = run()
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
