"""Product8k primary metrics with fixed denominators and original parse rules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .product_parser import to_binary_fold, to_nonnegative_finite_float, try_parse_json_with_think_cleanup


CONTINUOUS = ['item_weight_cn', 'item_length_cn', 'item_width_cn', 'item_height_cn']
FOLD = 'final_fold_flag'


def evaluate(rows: list[dict]) -> dict:
    """Score rows with ``output`` ground truth and ``inference_result`` prediction.

    Invalid labels are surfaced separately, as in the source evaluator.
    Invalid predictions remain in every primary metric denominator.
    Reported RMAE and F1 use percentage units.
    """
    error, denom = [0.] * 4, [0.] * 4
    eligible = valid_count = label_issues = tp = fp = fn = 0
    for row in rows:
        truth = try_parse_json_with_think_cleanup(row.get('output', '').strip()) or {}
        prediction = try_parse_json_with_think_cleanup(row.get('inference_result', '').strip()) or {}
        gt = [to_nonnegative_finite_float(truth.get(k)) for k in CONTINUOUS]
        pf = to_binary_fold(prediction.get(FOLD))
        gf = to_binary_fold(truth.get(FOLD))
        if any(v is None for v in gt) or gf is None:
            label_issues += 1
            continue
        pred = [to_nonnegative_finite_float(prediction.get(k)) for k in CONTINUOUS]
        valid = pf is not None and all(v is not None for v in pred)
        eligible += 1
        valid_count += int(valid)
        gt = gt[:1] + sorted(gt[1:], reverse=True)
        pred = pred[:1] + sorted(pred[1:], reverse=True) if valid else [0.] * 4
        for k in range(4):
            error[k] += abs(pred[k] - gt[k])
            denom[k] += abs(gt[k])
        if valid:
            tp += int(pf == gf == 1)
            fp += int(pf == 1 and gf == 0)
            fn += int(pf == 0 and gf == 1)
        else:
            fn += int(gf == 1)
            fp += int(gf == 0)
    return {'eligible_rows': eligible, 'valid_rows': valid_count, 'ground_truth_issues': label_issues,
            'weight_rmae_pct': 100 * error[0] / denom[0] if denom[0] > 1e-6 else 0.,
            'dimensions_rmae_pct': 100 * sum(error[1:]) / sum(denom[1:]) if sum(denom[1:]) > 1e-6 else 0.,
            'fold_f1_pct': 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.}


def main() -> None:
    """Evaluate a local JSONL file without overwriting existing results."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    with args.output.open('x') as stream:
        json.dump(evaluate(rows), stream, indent=2)


if __name__ == '__main__':
    main()
