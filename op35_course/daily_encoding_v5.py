"""Daily physiology encoding with explicit status and elapsed measurement age."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from op35_course import categorical_encoding_v2 as categorical_encoding

ENCODING = "daily_status_age_v5"
CONTRACT_VERSION = "op35-physiology-enhanced-daily-v5"
DAYS = 60
FEATURES = 29
WIDTH = 261
BIN_MICROSECONDS = 86400 * 1000000
WINDOW_MICROSECONDS = DAYS * BIN_MICROSECONDS
STATUSES = ("exact", "lt", "le", "gt", "ge", "absent")
FEATURE_NAMES = (
    "hemoglobin",
    "wbc",
    "platelets",
    "anc",
    "alc",
    "creatinine",
    "bun",
    "sodium",
    "potassium",
    "albumin",
    "ast",
    "alt",
    "alk_phos",
    "bilirubin_total",
    "egfr",
    "chloride",
    "bicarbonate_co2",
    "calcium_total",
    "glucose",
    "magnesium",
    "phosphate",
    "ldh",
    "weight_kg",
    "pulse_bpm",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "spo2_percent",
    "temperature_c",
)
REQUIRED_CELL_FIELDS = {
    "day_index",
    "feature_index",
    "value",
    "status",
    "collection_offset_us",
}
OPTIONAL_CELL_FIELDS = {
    "result_offset_us",
    "raw_operator",
    "source_family",
    "source_key",
    "canonical_unit",
    "measurement_count",
}
RAW_AUXILIARY_WIDTH = 8 * FEATURES + 1
MAX_INPUT_BATCH_BYTES = 64 * 1024 * 1024


def validate_daily_manifest_v5(manifest):
    if manifest.get("physiology_encoding") != ENCODING:
        raise ValueError("Explicit enhanced-daily encoding required")
    if tuple(manifest.get("feature_names", ())) != FEATURE_NAMES:
        raise ValueError("Expected the declared order of 29 physiology variables")
    if manifest.get("lookback_days") != DAYS:
        raise ValueError("Daily encoding requires 60 elapsed 24-hour bins")
    if manifest.get("daily_width", WIDTH) != WIDTH:
        raise ValueError("Daily encoding has 261 fields")
    if (
        manifest.get("physiology_contract_version", CONTRACT_VERSION)
        != CONTRACT_VERSION
    ):
        raise ValueError("Changed daily contract version")
    for key in ("context_numeric", "context_categorical"):
        if not isinstance(manifest.get(key), list):
            raise ValueError("Explicit raw clinical context coordinates required")
    if "physiology_history_constructed" in manifest["context_numeric"]:
        raise ValueError(
            "Construction flag is appended unscaled, not fitted as raw context"
        )


def _boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("Explicit boolean required for " + name)
    return bool(value)


def _integer(value, name):
    if type(value) is not int:
        raise ValueError("Integer source coordinate required: " + name)
    return value


def _parse_cells(value, constructed):
    try:
        cells = json.loads(value)
    except (ValueError, TypeError):
        raise ValueError("Malformed sparse daily cell JSON") from None
    if (
        not isinstance(cells, list)
        or len(cells) > DAYS * FEATURES
        or (not constructed and cells)
    ):
        raise ValueError("Unconstructed windows must have an empty sparse array")
    seen = set()
    for cell in cells:
        if (
            not isinstance(cell, dict)
            or not REQUIRED_CELL_FIELDS <= set(cell)
            or set(cell) - REQUIRED_CELL_FIELDS - OPTIONAL_CELL_FIELDS
        ):
            raise ValueError("Exact daily source-cell fields required")
        day = _integer(cell["day_index"], "day_index")
        feature = _integer(cell["feature_index"], "feature_index")
        offset = _integer(cell["collection_offset_us"], "collection_offset_us")
        if not 0 <= day < DAYS or not 0 <= feature < FEATURES:
            raise ValueError("Daily source-cell coordinate out of range")
        if (day, feature) in seen:
            raise ValueError(
                "Upstream daily selection must have unique day-variable cells"
            )
        seen.add((day, feature))
        if not day * BIN_MICROSECONDS <= offset < (day + 1) * BIN_MICROSECONDS:
            raise ValueError("Collection offset differs from half-open bin coordinate")
        status = cell["status"]
        if status not in STATUSES[:-1]:
            raise ValueError(
                "Sparse cells must contain an informative exact/bound status"
            )
        number = cell["value"]
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not np.isfinite(number)
        ):
            raise ValueError("Finite numeric value/bound required")
        converted = np.float32(number)
        if not np.isfinite(converted):
            raise ValueError("Source value cannot be represented as finite float32")
        result = cell.get("result_offset_us")
        if result is not None:
            result = _integer(result, "result_offset_us")
            if not offset <= result < WINDOW_MICROSECONDS:
                raise ValueError(
                    "Result availability must follow collection and precede cutoff"
                )
        family = cell.get("source_family")
        if family is not None and family not in ("lab", "vital"):
            raise ValueError("Unknown physiological source family")
        if family == "lab" and result is None:
            raise ValueError("Laboratory cells require result-availability offsets")
        operator = cell.get("raw_operator")
        if operator is not None:
            if not isinstance(operator, str):
                raise ValueError("Original source operator must be a string")
            operator = operator.strip().replace("≤", "<=").replace("≥", ">=")
            expected = {"exact": "=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[
                status
            ]
            if operator not in ((expected, "") if status == "exact" else (expected,)):
                raise ValueError("Source operator disagrees with canonical status")
        count = cell.get("measurement_count")
        if count is not None and (_integer(count, "measurement_count") <= 0):
            raise ValueError("Daily audit measurement count must be positive")
        yield day, feature, converted, status, offset


def encode_daily_cells_v5(cell_json, cutoff_known):
    """Return numeric values, eight auxiliary blocks, and a construction flag.

    The final raw auxiliary channel carries metadata for the existing four-array
    encoder seam. It is removed before constructing the 261-wide predictor tensor.
    """
    if len(cell_json) != len(cutoff_known):
        raise ValueError("Daily records and cutoff flags must be aligned")
    n = len(cell_json)
    raw = np.full((n, DAYS, FEATURES), np.nan, dtype=np.float32)
    auxiliary = np.zeros((n, DAYS, RAW_AUXILIARY_WIDTH), dtype=np.float32)
    for row, (payload, flag) in enumerate(zip(cell_json, cutoff_known)):
        known = _boolean(flag, "cutoff_known")
        cells = list(_parse_cells(payload, known))
        if not known:
            continue
        auxiliary[row, :, -1] = 1
        auxiliary[row, :, 5 * FEATURES : 6 * FEATURES] = 1  # absent
        auxiliary[row, :, 7 * FEATURES : 8 * FEATURES] = 1  # no history yet
        offsets = np.full((DAYS, FEATURES), -1, dtype=np.int64)
        for day, feature, number, status, offset in cells:
            raw[row, day, feature] = number
            auxiliary[row, day, STATUSES.index(status) * FEATURES + feature] = 1
            auxiliary[row, day, 5 * FEATURES + feature] = 0
            offsets[day, feature] = offset
        last = np.full(FEATURES, -1, dtype=np.int64)
        for day in range(DAYS):
            present = offsets[day] >= 0
            last[present] = offsets[day, present]
            history = last >= 0
            auxiliary[row, day, 7 * FEATURES : 8 * FEATURES] = ~history
            auxiliary[row, day, 6 * FEATURES : 7 * FEATURES] = np.where(
                history, ((day + 1) * BIN_MICROSECONDS - last) / WINDOW_MICROSECONDS, 0
            )
    return raw, auxiliary


def encode_daily_frame_v5(frame, manifest):
    """Bounded dataframe conversion; no statistics, fitting or outcome reads."""
    import pandas as pd

    validate_daily_manifest_v5(manifest)
    if not {"daily_cells_json", "cutoff_known"} <= set(frame.columns):
        raise ValueError("Sparse daily cells and explicit construction state required")
    flags = [_boolean(v, "cutoff_known") for v in frame["cutoff_known"]]
    if "context_cutoff_known" in frame:
        if flags != [
            _boolean(v, "context_cutoff_known") for v in frame["context_cutoff_known"]
        ]:
            raise ValueError("Physiology and clinical context cutoff states disagree")
    raw, auxiliary = encode_daily_cells_v5(frame["daily_cells_json"].tolist(), flags)
    numeric = (
        frame[manifest["context_numeric"]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )
    categorical = (
        frame[manifest["context_categorical"]].fillna("").astype(str).to_numpy()
    )
    return raw, auxiliary, numeric, categorical


def derive_daily_arrays_v5(trajectory, context, current):
    """Reconstruct model arrays; pre-update delta shares the age/60-day scale."""
    trajectory = np.asarray(trajectory)
    context = np.asarray(context)
    current = np.asarray(current)
    n = len(trajectory)
    if (
        trajectory.shape != (n, DAYS, WIDTH)
        or context.ndim != 2
        or len(context) != n
        or context.shape[1] < 1
        or current.shape != (n, context.shape[1] + WIDTH)
    ):
        raise ValueError("Daily transformed shapes differ from contract")
    for value in (trajectory, context, current):
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("Finite float32 daily arrays required")
    if not np.array_equal(current[:, : context.shape[1]], context):
        raise ValueError("Latest-state context prefix differs from shared context")
    constructed = context[:, -1]
    if not np.isin(constructed, (0, 1)).all():
        raise ValueError("Last context coordinate must be unscaled construction flag")
    status = trajectory[:, :, FEATURES : 7 * FEATURES].reshape(n, DAYS, 6, FEATURES)
    known = constructed.astype(bool)
    if (
        not np.isin(status, (0, 1)).all()
        or not np.equal(status[known].sum(axis=2), 1).all()
    ):
        raise ValueError("Known daily cells need exactly one binary result status")
    if np.any(trajectory[~known]) or np.any(current[~known, context.shape[1] :]):
        raise ValueError("Unconstructed physiology must stay all zero")
    age = trajectory[:, :, 7 * FEATURES : 8 * FEATURES]
    never = trajectory[:, :, 8 * FEATURES : 9 * FEATURES]
    if (
        not np.isin(never, (0, 1)).all()
        or (age < 0).any()
        or (age > 1).any()
        or np.any(age[never == 1])
    ):
        raise ValueError("Invalid actual measurement ages or no-history states")
    mask = status[:, :, :5].sum(axis=2).astype(np.float32)
    observed = trajectory[:, :, :FEATURES]
    if np.any(observed[mask == 0]):
        raise ValueError(
            "Absent daily numeric slots must remain neutral, not forward-filled"
        )
    latest = current[:, context.shape[1] :].reshape(n, 9, FEATURES)
    if (
        not np.isin(latest[:, 1:7], (0, 1)).all()
        or not np.equal(latest[known, 1:7].sum(axis=1), 1).all()
        or not np.isin(latest[:, 8], (0, 1)).all()
        or (latest[:, 7] < 0).any()
        or (latest[:, 7] > 1).any()
        or not np.array_equal(latest[known, 6], latest[known, 8])
        or np.any(latest[:, 0][latest[:, 6] == 1])
        or np.any(latest[:, 7][latest[:, 8] == 1])
    ):
        raise ValueError(
            "Latest-state status, whole-window history or actual age is invalid"
        )
    delta = np.zeros((n, DAYS, FEATURES), dtype=np.float32)
    delta[:, 1:] = np.where(never[:, :-1] == 0, age[:, :-1] + 1 / DAYS, 0)
    delta[~known] = 0
    return dict(
        trajectory=trajectory,
        context=context,
        current=current,
        observed=observed,
        mask=mask,
        delta=delta,
        auxiliary=trajectory[:, :, FEATURES:],
        notes=np.empty((n, 0), dtype=np.float32),
    )


class DailyPreprocessorV5:
    """TRAIN-fitted exact-cell scaling and the unchanged clinical-core encoding."""

    def transform(
        self,
        raw,
        auxiliary,
        numeric,
        categorical,
        note_embeddings=None,
        note_present=None,
    ):
        if note_embeddings is not None or note_present is not None:
            raise ValueError("Notes are outside the initial enhanced-daily comparison")
        validate_daily_manifest_v5(self.manifest)
        n = len(raw)
        if (
            raw.shape != (n, DAYS, FEATURES)
            or raw.dtype != np.float32
            or auxiliary.shape != (n, DAYS, RAW_AUXILIARY_WIDTH)
            or numeric.shape != (n, len(self.manifest["context_numeric"]))
            or categorical.shape != (n, len(self.manifest["context_categorical"]))
        ):
            raise ValueError("Raw enhanced-daily dimensions differ from fitted state")
        if not np.isfinite(auxiliary).all():
            raise ValueError("Enhanced-daily auxiliaries must be finite")
        flag = auxiliary[:, 0, -1]
        if not np.isin(flag, (0, 1)).all() or not np.all(
            auxiliary[:, :, -1] == flag[:, None]
        ):
            raise ValueError("Consistent construction metadata required")
        informative = np.isfinite(raw)
        present = (
            auxiliary[:, :, : 5 * FEATURES].reshape(n, DAYS, 5, FEATURES).sum(axis=2)
        )
        if not np.array_equal(informative, present == 1):
            raise ValueError(
                "Numeric/bound presence differs from explicit result status"
            )
        numeric_z = np.where(
            informative, (raw - self.lab_median) / self.lab_scale, 0
        ).astype(np.float32)
        trajectory = np.concatenate((numeric_z, auxiliary[:, :, :-1]), axis=2)
        from op35_course.neural_models_v2 import PreprocessorV2

        context_parts = [
            PreprocessorV2.scale(numeric, self.numeric_median, self.numeric_scale)
        ]
        if categorical_encoding.encoding_spec(self.manifest) is None:
            for column, vocabulary in enumerate(self.vocabularies):
                mapping = {v: i + 1 for i, v in enumerate(vocabulary)}
                codes = [mapping.get(str(v), 0) for v in categorical[:, column]]
                context_parts.append(
                    np.eye(len(vocabulary) + 1, dtype=np.float32)[codes]
                )
        else:
            context_parts.extend(
                categorical_encoding.transform(
                    categorical,
                    self.manifest,
                    self.vocabularies,
                    self.categorical_layout,
                )
            )
        context_parts.append(flag[:, None].astype(np.float32))
        context = np.concatenate(context_parts, axis=1).astype(np.float32)
        latest = np.zeros((n, WIDTH), dtype=np.float32)
        for row in range(n):
            if flag[row] == 0:
                continue
            latest[row, 6 * FEATURES : 7 * FEATURES] = 1
            latest[row, 8 * FEATURES : 9 * FEATURES] = 1
            for feature in range(FEATURES):
                days = np.flatnonzero(informative[row, :, feature])
                if not len(days):
                    continue
                day = int(days[-1])
                latest[row, feature] = trajectory[row, day, feature]
                for block in range(1, 7):
                    latest[row, block * FEATURES + feature] = trajectory[
                        row, day, block * FEATURES + feature
                    ]
                latest[row, 7 * FEATURES + feature] = (
                    trajectory[row, day, 7 * FEATURES + feature]
                    + (DAYS - day - 1) / DAYS
                )
                latest[row, 8 * FEATURES + feature] = 0
        return derive_daily_arrays_v5(
            trajectory,
            context,
            np.concatenate((context, latest), axis=1).astype(np.float32),
        )

    def state(self):
        result = {
            "manifest": self.manifest,
            "vocabularies": self.vocabularies,
            "arrays": {
                name: value.tolist()
                for name, value in vars(self).items()
                if isinstance(value, np.ndarray)
            },
        }
        if categorical_encoding.encoding_spec(self.manifest) is not None:
            expected = categorical_encoding.layout(self.manifest, self.vocabularies)
            if self.categorical_layout != expected:
                raise ValueError("Changed categorical layout")
            result["categorical_layout"] = expected
        return result

    @classmethod
    def from_state(cls, state):
        from op35_course.neural_models_v2 import validate_manifest

        validate_manifest(state["manifest"])
        validate_daily_manifest_v5(state["manifest"])
        obj = cls()
        obj.manifest = json.loads(json.dumps(state["manifest"]))
        obj.vocabularies = state["vocabularies"]
        if len(obj.vocabularies) != len(obj.manifest["context_categorical"]):
            raise ValueError("Saved categorical dimensions changed")
        if categorical_encoding.encoding_spec(obj.manifest) is not None:
            expected = categorical_encoding.layout(obj.manifest, obj.vocabularies)
            if state.get("categorical_layout") != expected:
                raise ValueError("Saved categorical layout changed")
            obj.categorical_layout = expected
        for name, value in state["arrays"].items():
            setattr(obj, name, np.asarray(value, dtype=np.float64))
        for name in ("lab_median", "lab_scale", "lab_mean"):
            value = getattr(obj, name, None)
            if (
                value is None
                or value.shape != (FEATURES,)
                or not np.isfinite(value).all()
            ):
                raise ValueError("Saved exact-cell physiology references invalid")
        count = len(obj.manifest["context_numeric"])
        for name in ("numeric_median", "numeric_scale"):
            value = getattr(obj, name, None)
            if value is None or value.shape != (count,) or not np.isfinite(value).all():
                raise ValueError("Saved clinical numeric references invalid")
        if (obj.lab_scale <= 0).any() or (obj.numeric_scale <= 0).any():
            raise ValueError("Saved preprocessing scales must be positive")
        return obj


def fit_daily_preprocessor_batches_v5(
    frame_batches,
    manifest,
    expected_rows,
    scratch_dir,
    batch_size=32,
    max_rows=128,
    max_scratch_bytes=512 * 1024 * 1024,
):
    """Exact column-wise TRAIN fit in private scratch, with bounded resident batches."""
    from op35_course.batch_inputs_v2 import validate_batch_frame
    from op35_course.neural_models import _stats

    validate_daily_manifest_v5(manifest)
    for value in (expected_rows, batch_size, max_rows, max_scratch_bytes):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value <= 0
        ):
            raise ValueError("Positive explicit preprocessing bounds required")
    if expected_rows > max_rows or batch_size > 64 or not Path(scratch_dir).is_dir():
        raise ValueError("Reviewed row, batch and private scratch bounds required")
    n_numeric = len(manifest["context_numeric"])
    planned_bytes = (
        expected_rows * DAYS * FEATURES + expected_rows * n_numeric
    ) * np.dtype(np.float32).itemsize
    if planned_bytes > max_scratch_bytes:
        raise ValueError("Enhanced-daily preprocessing scratch exceeds declared limit")
    maps = {}
    rows = 0
    seen = set()
    categories = [set() for _ in manifest["context_categorical"]]
    exact_counts = np.zeros(FEATURES, dtype=np.int64)
    constructed_count = 0
    with tempfile.TemporaryDirectory(
        prefix="op35-daily-preprocess-", dir=scratch_dir
    ) as directory:
        try:
            maps["exact"] = np.memmap(
                Path(directory) / "exact.bin",
                mode="w+",
                dtype=np.float32,
                shape=(expected_rows * DAYS, FEATURES),
            )
            maps["numeric"] = (
                np.memmap(
                    Path(directory) / "numeric.bin",
                    mode="w+",
                    dtype=np.float32,
                    shape=(expected_rows, n_numeric),
                )
                if n_numeric
                else np.empty((expected_rows, 0), dtype=np.float32)
            )
            for frame in frame_batches:
                validate_batch_frame(
                    frame, manifest, allowed_splits=("train",), max_rows=batch_size
                )
                if (
                    int(frame.memory_usage(index=True, deep=True).sum())
                    > MAX_INPUT_BATCH_BYTES
                ):
                    raise ValueError("Enhanced-daily input batch exceeds byte bound")
                ids = frame["visit_id"].tolist()
                if seen.intersection(ids) or rows + len(frame) > expected_rows:
                    raise ValueError("Duplicate or excess TRAIN visits")
                seen.update(ids)
                raw, auxiliary, numeric, categorical = encode_daily_frame_v5(
                    frame, manifest
                )
                exact = auxiliary[:, :, :FEATURES] == 1
                maps["exact"][rows * DAYS : (rows + len(frame)) * DAYS] = np.where(
                    exact, raw, np.nan
                ).reshape(-1, FEATURES)
                maps["numeric"][rows : rows + len(frame)] = numeric
                exact_counts += exact.sum(axis=(0, 1))
                constructed_count += int(auxiliary[:, 0, -1].sum())
                categorical_encoding.accumulate(categories, categorical, manifest)
                rows += len(frame)
            if rows != expected_rows:
                raise ValueError("Incomplete predetermined TRAIN cohort")
            result = DailyPreprocessorV5()
            result.manifest = json.loads(json.dumps(manifest))
            result.vocabularies = [sorted(values) for values in categories]
            if categorical_encoding.encoding_spec(manifest) is not None:
                result.categorical_layout = categorical_encoding.layout(
                    manifest, result.vocabularies
                )
            centers, scales, means = [], [], []
            for feature in range(FEATURES):
                column = maps["exact"][:, feature]
                center, scale = _stats(column[:, None])
                finite = column[np.isfinite(column)]
                centers.append(center[0])
                scales.append(scale[0])
                means.append(
                    float(np.mean(finite, dtype=np.float64)) if len(finite) else 0.0
                )
            result.lab_median = np.asarray(centers, dtype=np.float64)
            result.lab_scale = np.asarray(scales, dtype=np.float64)
            result.lab_mean = np.asarray(means, dtype=np.float64)
            center, scale = [], []
            for feature in range(n_numeric):
                c, s = _stats(maps["numeric"][:, feature : feature + 1])
                center.append(c[0])
                scale.append(s[0])
            result.numeric_median = np.asarray(center, dtype=np.float64)
            result.numeric_scale = np.asarray(scale, dtype=np.float64)
            result.current_median = result.current_scale = np.empty(0, dtype=np.float64)
            result.summary_median = result.summary_scale = np.empty(0, dtype=np.float64)
            result.note_mean = result.note_scale = np.empty(0, dtype=np.float32)
            audit = {
                "physiology_encoding": ENCODING,
                "training_rows": rows,
                "unique_visits": len(seen),
                "constructed_training_windows": constructed_count,
                "exact_cells_per_feature": exact_counts.tolist(),
                "unsupported_exact_scaling_features": [
                    FEATURE_NAMES[i] for i, v in enumerate(exact_counts) if not v
                ],
                "scratch_bytes": planned_bytes,
                "max_scratch_bytes": max_scratch_bytes,
                "max_rows": max_rows,
                "batch_size_limit": batch_size,
                "fitting": "TRAIN selected exact daily cells only;median/populationSD;visit-weighted overlapping windows",
                "construction_flag": "Appended after clinical scaling,unscaled binary",
                "numeric_forward_fill": False,
                "derived_history_summary_statistics_fitted": False,
                "manifest_sha256": hashlib.sha256(
                    json.dumps(manifest, sort_keys=True).encode()
                ).hexdigest(),
                "scratch_cleanup": "completed before return",
            }
        finally:
            for value in maps.values():
                if isinstance(value, np.memmap):
                    value.flush()
                    value._mmap.close()
            maps.clear()
            close = getattr(frame_batches, "close", None)
            if callable(close):
                close()
    return result, audit
