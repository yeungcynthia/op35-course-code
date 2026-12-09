"""Validate model input schema and partition metadata."""

import json

from op35_course.neural_models_v2 import validate_manifest
from op35_course.physiology_encoding_v3 import DAILY, encoding_for_manifest


def input_columns(manifest):
    validate_manifest(manifest)
    physiology = (
        ["daily_cells_json", "cutoff_known"]
        if encoding_for_manifest(manifest) == DAILY
        else ["trajectory_events_json"]
    )
    return list(
        dict.fromkeys(
            ["visit_id", "mrn_key", "split_set"]
            + physiology
            + [
                "feature_manifest_json",
                "institutional_patient_match",
                "preprocessing_contract",
            ]
            + manifest["context_numeric"]
            + manifest["context_categorical"]
            + manifest.get("provenance_fields", [])
            + list(manifest.get("required_provenance", {}))
        )
    )


def validate_batch_frame(frame, manifest, allowed_splits=("train",), max_rows=64):
    validate_manifest(manifest)
    if not allowed_splits or not set(allowed_splits).issubset({"train", "validation"}):
        raise ValueError(
            "Batch source permits TRAIN/validation only, never formal test"
        )
    if not 1 <= len(frame) <= max_rows:
        raise ValueError("Nonempty frame within the declared batch bound required")
    if not set(input_columns(manifest)).issubset(frame.columns):
        raise ValueError("Missing manifest-declared batch inputs/provenance")
    if (
        frame[["visit_id", "mrn_key", "split_set"]].isna().any().any()
        or frame["visit_id"].duplicated().any()
    ):
        raise ValueError("Missing or duplicate batch identity")
    if not frame["split_set"].isin(allowed_splits).all():
        raise ValueError("Batch contains a forbidden patient partition")
    if not frame["institutional_patient_match"].eq(True).fillna(False).all():
        raise ValueError("Unmatched institutional source row")
    if frame["feature_manifest_json"].isna().any():
        raise ValueError("Per-row manifest differs from the batch contract")
    # Every row is covered, but identical strings need only one parse within
    # this bounded batch. Distinct representations still undergo full equality.
    # Nonstring json.loads inputs retain their existing validation semantics.
    seen_manifest_strings = set()
    for value in frame["feature_manifest_json"]:
        if isinstance(value, str) and value in seen_manifest_strings:
            continue
        if json.loads(value) != manifest:
            raise ValueError("Per-row manifest differs from the batch contract")
        if isinstance(value, str):
            seen_manifest_strings.add(value)
    if (
        not frame["preprocessing_contract"]
        .eq(manifest["preprocessing_contract"])
        .fillna(False)
        .all()
    ):
        raise ValueError("Changed temporal preprocessing contract")
    if (
        "availability_mode" in manifest
        and not frame["availability_mode"]
        .eq(manifest["availability_mode"])
        .fillna(False)
        .all()
    ):
        raise ValueError("Changed availability regime")
    for name, expected in manifest.get("required_provenance", {}).items():
        if not frame[name].eq(expected).fillna(False).all():
            raise ValueError("Changed source provenance: " + name)
