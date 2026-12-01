"""ProductAttr's per-sample rewards and fixed response-level scalarization."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping

from .schema import DIMENSIONS, FOLD, PHYSICAL_FIELDS, WEIGHT, binary_number, label_set, load_answer, positive_number

RESPONSE_WEIGHTS = {
    "main": {"weight": 0.40, "dimensions": 0.40, "fold": 0.20},
    "five-task": {"weight": 0.32, "dimensions": 0.32, "fold": 0.16, "seasonality": 0.10, "festival": 0.10},
}
EPSILON = 1e-6


def _clean_response(response: str) -> str:
    for marker in ("<|endoftext|>", "<|im_end|>", "<pad>"):
        response = response.replace(marker, "")
    return response.strip()


def parse_five_task_response(response: str) -> dict | None:
    """Return the last complete JSON value only if it is an object."""
    response = _clean_response(response)
    decoder = json.JSONDecoder()
    best = (-1, -1)
    result = None
    for match in re.finditer(r"[\[{]", response):
        try:
            candidate, end = decoder.raw_decode(response, match.start())
        except (ValueError, RecursionError):
            continue
        position = (end, match.start())
        if position > best:
            best, result = position, candidate
    return result if isinstance(result, dict) else None


def parse_main_response(response: str) -> dict | None:
    """Use the legacy main-task object parsing, including one-object wrappers."""
    response = _clean_response(response)

    def parse(text: str) -> dict | None:
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            return None
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj[0]
        return None

    obj = parse(response)
    if obj is not None:
        return obj
    for pattern in (r"</think>\s*", r"</thinking>\s*", r"\n\n---\n\n"):
        end = re.search(pattern, response, flags=re.IGNORECASE)
        if end and (remaining := response[end.end():].strip()):
            obj = parse(remaining)
            if obj is not None:
                return obj
            response = remaining
            break
    fences = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", response, flags=re.DOTALL)
    if fences and (obj := parse(fences[-1])) is not None:
        return obj
    candidates = []
    for match in reversed(re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response)):
        obj = parse(match)
        if obj is not None:
            if any(field in obj for field in PHYSICAL_FIELDS):
                return obj
            candidates.append(obj)
    return candidates[0] if candidates else None


def _numeric(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _weight_reward(prediction: object, expected: float) -> float:
    """Use the lightweight-product bucket below 500 g, then relative accuracy."""
    predicted = _numeric(prediction)
    if not math.isfinite(predicted):
        predicted = 0.0
    if expected >= 500.0:
        return max(0.0, 1.0 - abs(predicted - expected) / (expected + EPSILON))
    bucket = math.ceil(expected / 50.0)
    lower, upper = max(0, bucket - 1) * 50.0, bucket * 50.0
    hit = predicted > 0.0 and math.ceil(predicted / 50.0) == bucket
    distance = max(lower - predicted, predicted - upper, 0.0)
    proximity = math.exp(-distance / 25.0)
    log_error = abs(math.log(predicted) - math.log(expected)) if predicted > 0.0 else math.inf
    ratio_score = max(0.0, 1.0 - log_error / math.log(4.0))
    return 0.60 * hit + 0.25 * proximity + 0.15 * ratio_score


def _dimensions_reward(prediction: Mapping, expected: Mapping) -> float:
    """Preserve the original relative-error reward on the named training axes."""
    sizes = [_numeric(prediction.get(field)) for field in DIMENSIONS]
    if not all(map(math.isfinite, sizes)):
        return 0.0
    wanted = [expected[field] for field in DIMENSIONS]
    error = sum(abs(value - truth) for value, truth in zip(sizes, wanted, strict=True))
    return max(0.0, 1.0 - error / (sum(wanted) + EPSILON))


def score_response(response: str, ground_truth: object, *, variant: str) -> dict[str, float]:
    """Score one decoded response using the main or FiveTask training contract."""
    weights = RESPONSE_WEIGHTS.get(variant)
    if weights is None:
        raise ValueError(f"unknown ProductAttr variant: {variant}")
    expected = load_answer(ground_truth, variant=variant)
    prediction = (
        parse_main_response(response) if variant == "main" else parse_five_task_response(response)
    )
    scores = dict.fromkeys(weights, 0.0)
    if prediction is not None:
        main = variant == "main"
        if main or positive_number(prediction.get(WEIGHT)):
            scores["weight"] = _weight_reward(prediction.get(WEIGHT), expected[WEIGHT])
        if main or all(positive_number(prediction.get(field)) for field in DIMENSIONS):
            scores["dimensions"] = _dimensions_reward(prediction, expected)
        fold = prediction.get(FOLD)
        if main or binary_number(fold):
            scores["fold"] = float(str(fold).strip().lower() == str(expected[FOLD]))
        if not main:
            for task in ("seasonality", "festival"):
                try:
                    actual = label_set(prediction, task)
                except ValueError:
                    continue
                wanted = label_set(expected, task)
                if task == "seasonality":
                    scores[task] = 2.0 * len(actual & wanted) / (len(actual) + len(wanted))
                else:
                    scores[task] = float(actual == wanted)

    result = {f"reward_{key}": value for key, value in scores.items()}
    result["response_level_rewards"] = sum(scores[key] * weight for key, weight in weights.items())
    return result
