"""Shared tensor utilities and patient split validation."""

import random

import numpy as np
import torch


def seed_everything(seed=576):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def assert_patient_disjoint(patient_ids, split):
    seen = {}
    for patient, assignment in zip(patient_ids, split):
        if assignment not in ("train", "validation", "test"):
            raise ValueError("Unknown split assignment")
        if patient in seen and seen[patient] != assignment:
            raise ValueError("A patient appears in more than one split")
        seen[patient] = assignment
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("All three fixed splits are required")


def _stats(x):
    """Finite-only, training-only statistics; entirely missing columns get 0/1."""
    x = np.asarray(x, dtype=np.float64)
    med = np.array(
        [np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in x.T]
    )
    # Unmeasured days must not shrink an analyte's physiological scale merely
    # because more missing grid positions were imputed to its reference value.
    scale = np.array(
        [c[np.isfinite(c)].std() if np.isfinite(c).any() else 1.0 for c in x.T]
    )
    scale[scale < 1e-6] = 1.0
    return med, scale


def history_features(raw):
    """Same-window reference features: latest, mean, min, max, delta, slope, count, age.

    No across-patient interpolation. Slopes are least-squares per observed day.
    """
    n, t, f = raw.shape
    valid = np.isfinite(raw)
    count = valid.sum(axis=1)
    days = np.arange(t)[None, :, None]
    first_i = np.where(valid, days, t).min(axis=1)
    last_i = np.where(valid, days, -1).max(axis=1)
    first = np.take_along_axis(raw, np.minimum(first_i, t - 1)[:, None, :], axis=1)[
        :, 0
    ]
    latest = np.take_along_axis(raw, np.maximum(last_i, 0)[:, None, :], axis=1)[:, 0]
    latest[count == 0] = np.nan
    first[count == 0] = np.nan
    total = np.where(valid, raw, 0).sum(axis=1)
    mean = total / np.maximum(count, 1)
    minimum = np.where(valid, raw, np.inf).min(axis=1)
    maximum = np.where(valid, raw, -np.inf).max(axis=1)
    minimum[count == 0] = np.nan
    maximum[count == 0] = np.nan
    mean[count == 0] = np.nan
    sx = (valid * days).sum(axis=1)
    sxx = (valid * days**2).sum(axis=1)
    sxy = (np.where(valid, raw, 0) * days).sum(axis=1)
    denom = count * sxx - sx**2
    slope = np.divide(
        count * sxy - sx * total, denom, out=np.full((n, f), np.nan), where=denom > 0
    )
    age = np.where(count > 0, t - 1 - last_i, t)
    current = np.concatenate((latest, age, count == 0), axis=1)
    summary = np.concatenate(
        (current, mean, minimum, maximum, latest - first, slope, count), axis=1
    )
    return current.astype(np.float32), summary.astype(np.float32)


def auxiliary_summaries(auxiliary):
    # Same history/status information supplied to neural and summary comparators.
    return np.concatenate(
        (
            auxiliary[:, -1],
            auxiliary.mean(axis=1),
            auxiliary.max(axis=1),
            auxiliary.sum(axis=1),
        ),
        axis=1,
    )
