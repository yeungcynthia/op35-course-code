"""Versioned model-input encoding selection, independent of source materialization."""

LEGACY = "legacy13_v1"
LEAN = "lean4_v1"
DAILY = "daily_status_age_v5"


def encoding_for_manifest(manifest):
    value = manifest.get("physiology_encoding", LEGACY)
    if value not in (LEGACY, LEAN, DAILY):
        raise ValueError("Explicit supported physiology encoding required")
    return value
