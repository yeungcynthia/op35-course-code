"""OP-35 MLP capacity experiment on synthetic development visits.

Run from the repository root after installing requirements.txt:
    python capacity_sweep.py --smoke
    python capacity_sweep.py > capacity_results.json

Both commands use only simulated training and validation data. For each
family, train one reference ensemble and four single-branch variants.
The study reused its frozen references. This example fits fresh references
because institutional checkpoints and inputs are private. The synthetic
context has fewer columns, so fitted model sizes and AP differ from the
report. Use --smoke for a short pipeline check, not for inference.

The JSON includes per-seed learning curves, validation AP, and paired AP
changes relative to each reference. Intervals condition on fitted scores
and omit selection uncertainty. No held-out test visits enter the sweep.
"""

import argparse
import copy
import json
import tempfile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from op35_course import demo
from op35_course.evaluation_v2 import (
    DEFAULT_SEEDS,
    aggregate_seed_probabilities,
    paired_ensemble_bootstrap_v2,
)
from op35_course.neural_models import assert_patient_disjoint, seed_everything

# Each tuple gives successive hidden widths for physiology and clinical context.
GRID = {
    "reference": ((32,), (16,)),
    "wider_physiology": ((64,), (16,)),
    "deeper_physiology": ((32, 32), (16,)),
    "wider_context": ((32,), (32,)),
    "deeper_context": ((32,), (16, 16)),
}
DROPOUT = {"current_mlp": 0.1, "full_history_mlp": 0.3}


def branch(inputs, widths, dropout):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(inputs, width), nn.ReLU()])
        inputs = width
    return nn.Sequential(*layers, nn.Dropout(dropout))


def make_model(family, variant, context_dim):
    physiology, context = GRID[variant]
    dropout = DROPOUT[family]
    days = 60 if family == "full_history_mlp" else 1
    # Retain the public model's input slicing and unknown-window masking.
    model = demo.make_model(family, context_dim)
    model.tabular = branch(days * demo.WIDTH, physiology, dropout)
    model.context = branch(context_dim, context, dropout)
    model.head = nn.Sequential(
        nn.Linear(physiology[-1] + context[-1], 16),
        nn.ReLU(), nn.Dropout(dropout), nn.Linear(16, 1),
    )
    return model


def check_geometry():
    """Verify all ten parameter counts at the study's original input width."""
    expected = {
        "current_mlp": [56721, 65617, 57777, 104513, 56993],
        "full_history_mlp": [549489, 1051153, 550545, 597281, 549761],
    }
    for family, counts in expected.items():
        for variant, count in zip(GRID, counts, strict=True):
            model = make_model(family, variant, 2970)
            if sum(p.numel() for p in model.parameters()) != count:
                raise ValueError(f"Unexpected geometry for {family}/{variant}")


def development_data():
    frame = demo.synthetic_visits()
    assert_patient_disjoint(frame.mrn_key, frame.split_set.replace("formal_test", "test"))
    frame = frame[frame.split_set.isin(["train", "validation"])].reset_index(drop=True)
    train = np.flatnonzero(frame.split_set == "train")
    valid = np.flatnonzero(frame.split_set == "validation")
    batches = (frame.iloc[train[i:i + 32]] for i in range(0, len(train), 32))
    with tempfile.TemporaryDirectory() as scratch:
        processor, _ = demo.fit_daily_preprocessor_batches_v5(
            batches, demo.MANIFEST, len(train), scratch
        )
    encoded = processor.transform(*demo.encode_daily_frame_v5(frame, demo.MANIFEST))
    arrays = {key: torch.from_numpy(value) for key, value in encoded.items()}
    labels = torch.tensor(frame.observed_dashboard_event.to_numpy(), dtype=torch.float32)
    return frame, arrays, labels, train, valid


def fit(model, arrays, y, train, valid, seed, settings):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    rng = np.random.default_rng(seed)
    best = patience_best = float("inf")
    stale = 0
    curve = []
    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        order = rng.permutation(train)
        total = 0.0
        for start in range(0, len(train), settings.batch_size):
            ids = order[start:start + settings.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(demo._as_batch(arrays, ids)), y[ids])
            total += loss.item() * len(ids)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(demo._as_batch(arrays, valid))
            bce = model.loss(logits, y[valid]).item()
        if not np.isfinite(bce):
            raise ValueError("Nonfinite validation loss")
        curve.append({"epoch": epoch, "train_bce": total / len(train), "validation_bce": bce})
        if bce < best:
            best, checkpoint, weights = bce, epoch, copy.deepcopy(model.state_dict())
        if bce < patience_best - settings.min_delta:
            patience_best, stale = bce, 0
        else:
            stale += 1
        if stale >= settings.patience:
            break
    model.load_state_dict(weights)
    scores = demo.predict(model, arrays, valid)
    return scores, dict(seed=seed, checkpoint=checkpoint, curve=curve,
                        ap=float(average_precision_score(y[valid].numpy(), scores)))


def run(smoke=False):
    check_geometry()
    settings = demo.FitSettings(max_epochs=2 if smoke else 15, weight_decay=0.001)
    draws = 20 if smoke else 1000
    frame, arrays, y, train, valid = development_data()
    visits = frame.iloc[valid][["visit_id", "mrn_key", "split_set", "observed_dashboard_event"]]
    output = {"data": "synthetic", "partition": "validation", "bootstrap_draws": draws}
    for family in DROPOUT:
        rows, results = [], {}
        for variant in GRID:
            fits = []
            for seed in DEFAULT_SEEDS:
                seed_everything(seed)
                model = make_model(family, variant, arrays["context"].shape[1])
                scores, record = fit(model, arrays, y, train, valid, seed, settings)
                fits.append(record)
                rows.append(visits.assign(model=variant, seed=seed, probability=scores))
            results[variant] = {"fits": fits, "parameters": sum(p.numel() for p in model.parameters())}
        ensemble = aggregate_seed_probabilities(pd.concat(rows), tuple(GRID), "validation")
        for variant, result in results.items():
            group = ensemble[ensemble.model == variant]
            result["ap"] = float(average_precision_score(group.observed_dashboard_event, group.probability))
            if variant != "reference":
                paired = paired_ensemble_bootstrap_v2(
                    ensemble, "validation", "average_precision", model_a=variant,
                    model_b="reference", replicates=draws, seed=576,
                )
                result["change_from_reference"] = paired["differences"]["average_precision"]
        output[family] = {"variants": results, "selected": max(GRID, key=lambda v: results[v]["ap"])}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Two epochs and 20 bootstrap draws.")
    torch.set_num_threads(1)
    print(json.dumps(run(parser.parse_args().smoke), indent=2, allow_nan=False))
