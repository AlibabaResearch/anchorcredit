"""Shared response schema for the two ProductAttr variants."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping

WEIGHT = "item_weight_cn"
DIMENSIONS = ("item_length_cn", "item_width_cn", "item_height_cn")
FOLD = "final_fold_flag"
PHYSICAL_FIELDS = (WEIGHT, *DIMENSIONS, FOLD)
LABELS = {
    "seasonality": ("Spring", "Summer", "Autumn", "Winter", "Non Seasonal"),
    "festival": (
        "Christmas", "Halloween", "Spring Festival", "New Year",
        "Easter", "Carnival", "Eid al-Fitr", "Non Festive",
    ),
}
VARIANTS = ("main", "five-task")


def positive_number(value: object) -> bool:
    """Require a positive finite number encoded as a JSON number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value > 0.0
    except OverflowError:
        return False


def binary_number(value: object) -> bool:
    return type(value) in (int, float) and value in (0, 1)


def canonical_labels(value: object, task: str) -> list[str]:
    """Validate a label array and return accepted spellings in its original order."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{task} must be a nonempty JSON array")
    if task == "festival" and len(value) != 1:
        raise ValueError("festival must contain exactly one label")
    allowed = {label.casefold(): label for label in LABELS[task]}
    result = []
    for item in value:
        key = " ".join(item.casefold().split()) if isinstance(item, str) else ""
        if key not in allowed:
            raise ValueError(f"{task} contains an unknown label")
        result.append(allowed[key])
    if len(set(result)) != len(result):
        raise ValueError(f"{task} contains duplicate labels")
    if len(result) > 1 and LABELS[task][-1] in result:
        raise ValueError(f"{task} cannot combine its background label with other labels")
    return result


def label_set(row: Mapping, task: str) -> set[str]:
    return {label.lower() for label in canonical_labels(row.get(task), task)}


def validate_answer(value: object, *, variant: str) -> dict:
    """Validate exact field coverage and types in a ground-truth answer."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown ProductAttr variant: {variant}")
    fields = PHYSICAL_FIELDS if variant == "main" else (*PHYSICAL_FIELDS, *LABELS)
    if not isinstance(value, Mapping) or set(value) != set(fields):
        raise ValueError(f"{variant} answer must contain exactly {', '.join(fields)}")
    for field in (WEIGHT, *DIMENSIONS):
        if not positive_number(value[field]):
            raise ValueError(f"{field} must be a positive finite JSON number")
    if not binary_number(value[FOLD]):
        raise ValueError(f"{FOLD} must be numeric 0 or 1")
    result = {field: value[field] for field in (*DIMENSIONS, WEIGHT)}
    result[FOLD] = int(value[FOLD])
    if variant == "five-task":
        result.update({task: canonical_labels(value[task], task) for task in LABELS})
    return result


def load_answer(value: object, *, variant: str) -> dict:
    if isinstance(value, str):
        value = json.loads(value)
    return validate_answer(value, variant=variant)
