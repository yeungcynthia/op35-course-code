"""Explicit opt-in member encoding. No source timing or clinical normalization."""

import json

import numpy as np

VERSION = "member_indicators_v1"
FLAGS = ("missing", "empty", "unseen_member")


def encoding_spec(manifest):
    version = manifest.get("context_encoding_version")
    if version is None:
        if "context_set_fields" in manifest:
            raise ValueError("Set declarations require an explicit encoding version")
        return None
    fields = manifest.get("context_set_fields")
    if (
        version != VERSION
        or not isinstance(fields, list)
        or any(not isinstance(x, str) for x in fields)
    ):
        raise ValueError("Unsupported categorical encoding contract")
    if len(fields) != len(set(fields)) or not set(fields).issubset(
        manifest["context_categorical"]
    ):
        raise ValueError("Invalid categorical set declarations")
    return {"version": VERSION, "set_fields": list(fields)}


def parse_set(value):
    # encode_frame_v2 serializes pandas missing cells as ''. Never coerce JSON
    # null, malformed payloads or non-string members into plausible memberships.
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if not isinstance(value, str):
        raise ValueError("Set input must be a serialized string array or missing")
    if value in ("", "nan", "<NA>"):
        return None
    try:
        members = json.loads(value)
    except (ValueError, TypeError):
        raise ValueError("Malformed categorical set JSON") from None
    if not isinstance(members, list) or any(
        not isinstance(x, str) or not x.strip() for x in members
    ):
        raise ValueError("Categorical set must contain nonblank strings")
    return sorted(set(members))


def accumulate(categories, categorical, manifest):
    spec = encoding_spec(manifest)
    if categorical.ndim != 2 or categorical.shape[1] != len(categories):
        raise ValueError("Categorical dimensions differ from manifest")
    sets = set(spec["set_fields"]) if spec else set()
    for j, field in enumerate(manifest["context_categorical"]):
        for value in categorical[:, j]:
            if field in sets:
                members = parse_set(value)
                if members is not None:
                    categories[j].update(members)
            elif value is not None and str(value) not in ("", "nan", "<NA>"):
                categories[j].add(str(value))


def layout(manifest, vocabularies):
    spec = encoding_spec(manifest)
    if spec is None:
        raise ValueError("Member layout requires an explicit version")
    if len(vocabularies) != len(manifest["context_categorical"]):
        raise ValueError("Vocabulary count differs from manifest")
    result = []
    for field, vocabulary in zip(manifest["context_categorical"], vocabularies):
        if (
            not isinstance(vocabulary, list)
            or any(not isinstance(x, str) or not x.strip() for x in vocabulary)
            or vocabulary != sorted(set(vocabulary))
        ):
            raise ValueError("Invalid saved vocabulary order or content")
        is_set = field in spec["set_fields"]
        result.append(
            {
                "field": field,
                "kind": "set" if is_set else "scalar",
                "members": list(vocabulary),
                "flags": list(FLAGS) if is_set else ["unknown"],
                "width": len(vocabulary) + (3 if is_set else 1),
            }
        )
    return {"version": VERSION, "set_fields": spec["set_fields"], "fields": result}


def transform(categorical, manifest, vocabularies, saved_layout):
    expected = layout(manifest, vocabularies)
    if saved_layout != expected:
        raise ValueError("Saved categorical layout differs from contract")
    parts = []
    for j, item in enumerate(expected["fields"]):
        vocabulary = item["members"]
        if item["kind"] == "scalar":
            mapping = {v: i + 1 for i, v in enumerate(vocabulary)}
            parts.append(
                np.eye(len(vocabulary) + 1, dtype=np.float32)[
                    [mapping.get(str(v), 0) for v in categorical[:, j]]
                ]
            )
            continue
        encoded = np.zeros((len(categorical), item["width"]), dtype=np.float32)
        mapping = {v: i for i, v in enumerate(vocabulary)}
        for row, value in enumerate(categorical[:, j]):
            members = parse_set(value)
            if members is None:
                encoded[row, len(vocabulary)] = 1
            elif not members:
                encoded[row, len(vocabulary) + 1] = 1
            else:
                for member in members:
                    encoded[row, mapping.get(member, len(vocabulary) + 2)] = 1
        parts.append(encoded)
    return parts
