"""Evaluate ProductAttr-FiveTask predictions with task-independent failure handling."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import fmean

from ..productattr.rewards import parse_five_task_response
from ..productattr.schema import (
    DIMENSIONS, FOLD, LABELS, WEIGHT, binary_number, label_set, load_answer,
    positive_number, validate_answer,
)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _per_class(truths: list[set[str]], guesses: list[set[str]], labels: tuple[str, ...]) -> dict:
    result = {}
    for label in labels:
        tp = sum(label in truth and label in guess for truth, guess in zip(truths, guesses, strict=True))
        fp = sum(label not in truth and label in guess for truth, guess in zip(truths, guesses, strict=True))
        fn = sum(label in truth and label not in guess for truth, guess in zip(truths, guesses, strict=True))
        tn = len(truths) - tp - fp - fn
        recall = _ratio(tp, tp + fn)
        result[label] = {
            "support": tp + fn,
            "predicted_positive": tp + fp,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": _ratio(tp, tp + fp),
            "recall": recall,
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "one_vs_rest_balanced_accuracy": (recall + _ratio(tn, tn + fp)) / 2.0,
        }
    return result


def _class_report(task: str, truths: list[set[str]], guesses: list[set[str]]) -> dict:
    classes = tuple(label.lower() for label in LABELS[task])
    metrics = _per_class(truths, guesses, classes)
    positive = [metrics[label] for label in classes[:-1]]
    valid = sum(map(bool, guesses))
    report = {
        "exact_set_accuracy": fmean(truth == guess for truth, guess in zip(truths, guesses, strict=True)),
        "valid_prediction_rows": valid,
        "invalid_prediction_rows": len(guesses) - valid,
        "per_class": metrics,
    }
    positive_f1 = fmean(m["f1"] for m in positive)
    if task == "seasonality":
        tp, fp, fn = (sum(m[k] for m in positive) for k in ("tp", "fp", "fn"))
        report.update(
            mean_sample_dice=fmean(
                2 * len(truth & guess) / (len(truth) + len(guess))
                for truth, guess in zip(truths, guesses, strict=True)
            ),
            positive_macro_f1=positive_f1,
            positive_micro_f1=_ratio(2 * tp, 2 * tp + fp + fn),
            positive_macro_balanced_accuracy=fmean(m["one_vs_rest_balanced_accuracy"] for m in positive),
        )
    else:
        report.update(
            macro_f1_8_class=fmean(m["f1"] for m in metrics.values()),
            positive_macro_f1_7_class=positive_f1,
            balanced_accuracy_8_class=fmean(m["recall"] for m in metrics.values()),
        )
    return report


def _prediction(record: Mapping) -> dict | None:
    for key in ("raw_response", "responses", "prediction", "inference_result"):
        value = record.get(key)
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, str) and value.strip():
            return parse_five_task_response(value)
    return None


def evaluate(records: Iterable[Mapping]) -> dict:
    """Score all FiveTask targets independently on the fixed row set.

    Accepts JSON-answer pairs or saved model-text rows. A missing or invalid task
    remains in its denominator and does not discard other valid tasks.
    """
    seen = 0
    parsed = exact = 0
    weight_valid = dim_valid = fold_valid = 0
    weight_error = weight_truth = dim_error = dim_truth = 0.0
    tp = fp = fn = 0
    label_truths: dict[str, list[set[str]]] = {task: [] for task in LABELS}
    label_guesses: dict[str, list[set[str]]] = {task: [] for task in LABELS}

    for seen, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise ValueError(f"row {seen} must be an object")
        try:
            expected = load_answer(record.get("ground_truth", record.get("output")), variant="five-task")
        except ValueError as exc:
            raise ValueError(f"row {seen}: invalid FiveTask ground truth: {exc}") from exc
        prediction = _prediction(record)
        parsed += prediction is not None
        guess = prediction if prediction is not None else {}
        try:
            validate_answer(guess, variant="five-task")
        except ValueError:
            pass
        else:
            exact += 1

        has_weight = positive_number(guess.get(WEIGHT))
        weight_valid += has_weight
        weight_error += abs((guess[WEIGHT] if has_weight else 0.0) - expected[WEIGHT])
        weight_truth += expected[WEIGHT]
        has_dims = all(positive_number(guess.get(field)) for field in DIMENSIONS)
        dim_valid += has_dims
        want_dims = sorted(expected[field] for field in DIMENSIONS)
        got_dims = sorted(guess[field] for field in DIMENSIONS) if has_dims else [0.0] * len(DIMENSIONS)
        dim_error += sum(abs(got - want) for got, want in zip(got_dims, want_dims, strict=True))
        dim_truth += sum(want_dims)
        fold = guess.get(FOLD)
        has_fold = binary_number(fold)
        fold_valid += has_fold
        if expected[FOLD] == 1:
            if has_fold and fold == 1:
                tp += 1
            else:
                fn += 1
        elif not has_fold or fold == 1:
            fp += 1
        for task in LABELS:
            label_truths[task].append(label_set(expected, task))
            try:
                labels = label_set(guess, task)
            except ValueError:
                labels = set()
            label_guesses[task].append(labels)

    if not seen:
        raise ValueError("expected at least one FiveTask evaluation row")
    return {
        "rows": seen,
        "metric_scale": "fraction",
        "parseable_json_rows": parsed,
        "exact_schema_valid_rows": exact,
        "strict_schema_coverage": exact / seen,
        "physical": {
            "weight_relative_mae": _ratio(weight_error, weight_truth),
            "dimension_relative_mae": _ratio(dim_error, dim_truth),
            "fold_f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "fold_precision": _ratio(tp, tp + fp),
            "fold_recall": _ratio(tp, tp + fn),
            "fold_confusion": {"tp": tp, "fp": fp, "fn": fn},
            "task_validity": {
                "weight_valid_rows": weight_valid,
                "dimension_valid_rows": dim_valid,
                "fold_valid_rows": fold_valid,
            },
        },
        **{task: _class_report(task, label_truths[task], label_guesses[task]) for task in LABELS},
    }


def _load_input(path: Path) -> list:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [json.loads(line) for line in text.splitlines() if line.strip()]

    rows = []
    for record in value if isinstance(value, list) else [value]:
        # ROLL's VLM rollout JSONL writes one object of columns per dump line.
        if isinstance(record, Mapping) and isinstance(record.get("ground_truth"), list):
            responses = record.get("responses")
            if not isinstance(responses, list) or len(responses) != len(record["ground_truth"]):
                raise ValueError("ROLL dump has unaligned ground_truth and responses columns")
            rows.extend(
                {"ground_truth": truth, "raw_response": response}
                for truth, response in zip(record["ground_truth"], responses, strict=True)
            )
        else:
            rows.append(record)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--predictions", dest="input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-rows", type=int)
    args = parser.parse_args()
    rows = _load_input(args.input)
    if args.expected_rows is not None and len(rows) != args.expected_rows:
        parser.error(f"read {len(rows)} evaluation rows; expected {args.expected_rows}")
    report = json.dumps(evaluate(rows), indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
