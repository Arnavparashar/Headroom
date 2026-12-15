"""data/gpus.json is maintained by hand; these checks catch incomplete entries."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

GPUS = json.loads((Path(__file__).parent.parent / "data" / "gpus.json").read_text(encoding="utf-8"))

FIELDS = {
    "id": {"type": "string", "pattern": "^[a-z0-9-]+$"},
    "name": {"type": "string", "minLength": 1},
    "vendor": {"enum": ["NVIDIA", "Apple", "AMD"]},
    "category": {"enum": ["consumer", "datacenter", "apple", "amd_consumer", "amd_datacenter"]},
    "memory_gib": {"type": "number", "exclusiveMinimum": 0},
    "memory_bandwidth_gbps": {"type": "number", "exclusiveMinimum": 0},
    "multi_gpu": {"type": "boolean"},
    "allowed_counts": {
        "type": "array", "minItems": 1, "uniqueItems": True,
        "items": {"type": "integer", "minimum": 1},
    },
    "usable_fraction": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
    "source_url": {"type": "string", "pattern": "^https://[^ ]+$"},
    "notes": {"type": "string"},
}

SCHEMA = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "properties": FIELDS,
        "required": list(FIELDS),
        "additionalProperties": False,
    },
}


def test_every_entry_matches_the_schema():
    errors = [
        f"{list(e.absolute_path)}: {e.message}"
        for e in Draft202012Validator(SCHEMA).iter_errors(GPUS)
    ]
    assert errors == []


def test_ids_are_unique():
    ids = [g["id"] for g in GPUS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("gpu", GPUS, ids=lambda g: g["id"])
def test_entry_is_consistent(gpu):
    assert gpu["allowed_counts"][0] == 1
    assert gpu["multi_gpu"] is (len(gpu["allowed_counts"]) > 1)


@pytest.mark.parametrize("gpu", GPUS, ids=lambda g: g["id"])
def test_usable_fraction_default_and_label(gpu):
    if gpu["category"] == "apple":
        assert gpu["usable_fraction"] == (0.75 if gpu["memory_gib"] > 36 else 0.67)
        assert "community-reported, not documented by Apple" in gpu["notes"]
    else:
        assert gpu["usable_fraction"] == 0.92
        assert "vLLM default through v0.33" in gpu["notes"]
