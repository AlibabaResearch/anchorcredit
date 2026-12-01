"""Evaluate the preregistered Nutrition5k Macro-3 reduced task.

The task predicts only fat, carbohydrate, and protein.  The primary metric is
the fixed-denominator, failure-aware macro Relative MAE used by the five-target
Nutrition5k evaluator, restricted to these three active targets.  A response
that does not contain all three finite, non-negative predictions is treated as
a failed response and receives the zero-prediction error for all three targets.

Paired comparisons resample dish ids, reuse one sampled index vector across
all three targets, and recompute each target's ratio-of-sums Relative MAE before
forming the macro average.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from . import _nutrition_support as base
MACRO3_ATTRS: Tuple[str, ...] = ('fat_g', 'carb_g', 'protein_g')
DEFAULT_EXPECTED_DISHES = 507
DEFAULT_BOOTSTRAP_SAMPLES = 20000
DEFAULT_BOOTSTRAP_SEED = 42

def _ground_truth_from_row(row: Mapping[str, Any]) -> Dict[str, float]:
    parsed = base._parse_json_object(row.get('ground_truth'))
    source: Mapping[str, Any] = parsed if parsed is not None else row
    result: Dict[str, float] = {}
    for attr in MACRO3_ATTRS:
        value: Any = None
        found = False
        for alias in base.GROUND_TRUTH_ALIASES[attr]:
            if alias in source:
                value = source[alias]
                found = True
                break
        if not found or not base._is_finite_number(value) or float(value) < 0.0:
            raise ValueError(f'invalid Macro-3 ground truth for {attr}: {value!r}')
        result[attr] = float(value)
    return result

def load_manifest(path: str) -> List[Dict[str, Any]]:
    """Load only dish id and Macro-3 labels, avoiding image-byte columns."""
    manifest_path = Path(path)
    suffix = manifest_path.suffix.lower()
    if suffix in {'.parquet', '.pq'}:
        import pandas as pd
        import pyarrow.parquet as parquet
        columns = set(parquet.ParquetFile(manifest_path).schema.names)
        if 'dish_id' not in columns:
            raise ValueError(f'manifest has no dish_id column: {manifest_path}')
        if 'ground_truth' in columns:
            selected_columns = ['dish_id', 'ground_truth']
        elif all((attr in columns for attr in MACRO3_ATTRS)):
            selected_columns = ['dish_id', *MACRO3_ATTRS]
        else:
            raise ValueError(f'manifest has neither ground_truth nor Macro-3 columns: {manifest_path}')
        raw_rows = pd.read_parquet(manifest_path, columns=selected_columns).to_dict(orient='records')
    elif suffix in {'.jsonl', '.ndjson'}:
        raw_rows = base._read_jsonl(manifest_path)
    elif suffix == '.json':
        parsed = json.loads(manifest_path.read_text(encoding='utf-8'))
        if not isinstance(parsed, list) or not all((isinstance(row, dict) for row in parsed)):
            raise ValueError(f'JSON manifest must be an array of objects: {manifest_path}')
        raw_rows = parsed
    elif suffix == '.csv':
        with manifest_path.open(encoding='utf-8', newline='') as handle:
            raw_rows = list(csv.DictReader(handle))
    else:
        raise ValueError(f'unsupported manifest type: {manifest_path}')
    manifest: List[Dict[str, Any]] = []
    seen = set()
    for (index, row) in enumerate(raw_rows):
        dish_id = str(row.get('dish_id', '')).strip()
        if not dish_id:
            raise ValueError(f'manifest row {index} has no dish_id')
        if dish_id in seen:
            raise ValueError(f'duplicate dish_id in manifest: {dish_id}')
        seen.add(dish_id)
        manifest.append({'index': index, 'dish_id': dish_id, 'ground_truth': _ground_truth_from_row(row)})
    if not manifest:
        raise ValueError(f'empty manifest: {manifest_path}')
    return manifest

def _build_detail(model_name: str, manifest_row: Mapping[str, Any], raw_row: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    prediction = base._prediction_from_row(raw_row) if raw_row is not None else None
    json_parseable = isinstance(prediction, dict)
    prediction = prediction or {}
    prediction_keys = {str(key) for key in prediction}
    required_keys = set(MACRO3_ATTRS)
    missing_fields = [attr for attr in MACRO3_ATTRS if attr not in prediction]
    invalid_fields = [attr for attr in MACRO3_ATTRS if attr in prediction and (not base._is_finite_number(prediction[attr]))]
    negative_fields = [attr for attr in MACRO3_ATTRS if attr in prediction and base._is_finite_number(prediction[attr]) and (float(prediction[attr]) < 0.0)]
    extra_fields = sorted(prediction_keys - required_keys)
    values: Dict[str, Optional[float]] = {}
    per_attr: Dict[str, Dict[str, Any]] = {}
    for attr in MACRO3_ATTRS:
        raw_value = prediction.get(attr)
        valid = base._is_finite_number(raw_value) and float(raw_value) >= 0.0
        pred_value = float(raw_value) if valid else None
        ground_truth = float(manifest_row['ground_truth'][attr])
        reward = base._nutrition_reward(pred_value, ground_truth)
        factor_two = base._within_factor_two(pred_value, ground_truth)
        values[attr] = pred_value
        per_attr[attr] = {'prediction': pred_value, 'ground_truth': ground_truth, 'valid': valid, 'absolute_error': abs(pred_value - ground_truth) if pred_value is not None else None, 'reward': reward, 'within_factor_two': factor_two}
    active_complete = json_parseable and (not missing_fields)
    active_numeric = active_complete and (not invalid_fields)
    active_nonnegative = active_numeric and (not negative_fields)
    strict_schema_valid = active_nonnegative and (not extra_fields)
    full_text = str(raw_row.get('full_text') or '') if raw_row is not None else ''
    finish_reason = raw_row.get('finish_reason') if raw_row is not None else None
    explicit_truncated = raw_row.get('truncated') if raw_row is not None else None
    truncated = bool(explicit_truncated) if isinstance(explicit_truncated, bool) else finish_reason in {'length', 'max_tokens'}
    return {'model': model_name, 'dish_id': manifest_row['dish_id'], 'dataset_index': manifest_row['index'], 'returned': raw_row is not None, 'json_parseable': json_parseable, 'active_attr_complete': active_complete, 'active_attr_numeric': active_numeric, 'active_attr_nonnegative': active_nonnegative, 'strict_schema_valid': strict_schema_valid, 'missing_fields': missing_fields, 'invalid_fields': invalid_fields, 'negative_fields': negative_fields, 'extra_fields': extra_fields, 'prediction': values, 'per_attr': per_attr, 'sample_reward': statistics.fmean((per_attr[attr]['reward'] for attr in MACRO3_ATTRS)) if strict_schema_valid else 0.0, 'all_three_within_factor_two': strict_schema_valid and all((per_attr[attr]['within_factor_two'] for attr in MACRO3_ATTRS)), 'full_text_chars': len(full_text), 'completion_tokens': base._completion_tokens(raw_row), 'finish_reason': finish_reason, 'truncated': truncated}

def evaluate_model(model_name: str, prediction_path: str, manifest: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rows = base._read_jsonl(Path(prediction_path))
    resolved = base._resolve_prediction_rows(rows, manifest)
    details = [_build_detail(model_name, item, resolved.get(str(item['dish_id']))) for item in manifest]
    total = len(details)
    validity = {'total_dishes': total, 'returned': sum((detail['returned'] for detail in details)), 'returned_rate': statistics.fmean((float(detail['returned']) for detail in details)), 'json_parse_rate': statistics.fmean((float(detail['json_parseable']) for detail in details)), 'active_attr_complete_rate': statistics.fmean((float(detail['active_attr_complete']) for detail in details)), 'active_attr_nonnegative_rate': statistics.fmean((float(detail['active_attr_nonnegative']) for detail in details)), 'strict_schema_valid_rate': statistics.fmean((float(detail['strict_schema_valid']) for detail in details))}
    attributes: Dict[str, Dict[str, Any]] = {}
    factor_two_by_attr: Dict[str, float] = {}
    for attr in MACRO3_ATTRS:
        failed = [not detail['strict_schema_valid'] for detail in details]
        items = [detail['per_attr'][attr] for detail in details]
        errors = [float(item['ground_truth']) if is_failed else float(item['absolute_error']) for (item, is_failed) in zip(items, failed)]
        ground_truths = [float(item['ground_truth']) for item in items]
        denominator = sum(ground_truths)
        valid_items = [item for (detail, item) in zip(details, items) if detail['strict_schema_valid'] and item['valid']]
        valid_denominator = sum((float(item['ground_truth']) for item in valid_items))
        attributes[attr] = {'total_n': total, 'failure_n': sum(failed), 'mae': statistics.fmean(errors), 'relative_mae_pct': 100.0 * sum(errors) / denominator if denominator > 0.0 else None, 'ground_truth_mean': statistics.fmean(ground_truths), 'valid_only_n': len(valid_items), 'valid_only_relative_mae_pct': 100.0 * sum((float(item['absolute_error']) for item in valid_items)) / valid_denominator if valid_denominator > 0.0 else None}
        factor_two_by_attr[attr] = statistics.fmean((float(detail['strict_schema_valid'] and item['within_factor_two']) for (detail, item) in zip(details, items)))
    character_lengths = [float(d['full_text_chars']) for d in details if d['returned']]
    token_lengths = [float(d['completion_tokens']) for d in details if d['completion_tokens'] is not None]
    finish_reason_counter = Counter((str(d['finish_reason']) for d in details if d['finish_reason'] is not None))
    valid_tuples = [tuple((d['prediction'][attr] for attr in MACRO3_ATTRS)) for d in details if d['strict_schema_valid']]
    return ({'name': model_name, 'prediction_path': str(Path(prediction_path).resolve()), 'validity': validity, 'failure_aware': {'definition': 'fixed-denominator Macro-3 MAE; any response without all three finite, non-negative active predictions in an exact three-key JSON object uses abs(0-ground_truth) for all three', 'invalid_response_policy': 'zero_prediction_error_for_all_three_active_attributes', 'attributes': attributes, 'macro_relative_mae_pct': statistics.fmean((float(attributes[attr]['relative_mae_pct']) for attr in MACRO3_ATTRS))}, 'end_to_end': {'fixed_three_attribute_reward_mean': statistics.fmean((float(d['sample_reward']) for d in details)), 'macro_within_factor_two_rate': statistics.fmean(factor_two_by_attr.values()), 'all_three_within_factor_two_rate': statistics.fmean((float(d['all_three_within_factor_two']) for d in details)), 'attributes': {attr: {'within_factor_two_rate': factor_two_by_attr[attr]} for attr in MACRO3_ATTRS}}, 'diagnostics': {'response_length_chars': base._summary(character_lengths), 'completion_tokens': base._summary(token_lengths), 'finish_reason_counts': dict(finish_reason_counter), 'truncated_rate': statistics.fmean((float(d['truncated']) for d in details)), 'unique_prediction_tuples': len(set(valid_tuples))}}, details)

def _bootstrap_macro_relative_ci(deltas_by_attr: Mapping[str, Sequence[float]], ground_truths_by_attr: Mapping[str, Sequence[float]], samples: int, seed: int) -> Optional[List[float]]:
    if samples <= 0 or not deltas_by_attr:
        return None
    counts = {len(values) for values in deltas_by_attr.values()}
    counts.update((len(values) for values in ground_truths_by_attr.values()))
    if len(counts) != 1 or not counts:
        raise ValueError('Macro-3 bootstrap requires aligned non-empty attribute vectors')
    count = counts.pop()
    if count == 0:
        return None
    rng = random.Random(seed)
    estimates: List[float] = []
    for _ in range(samples):
        indices = [rng.randrange(count) for _ in range(count)]
        per_attr: List[float] = []
        for attr in MACRO3_ATTRS:
            denominator = sum((ground_truths_by_attr[attr][index] for index in indices))
            if denominator <= 0.0:
                break
            per_attr.append(100.0 * sum((deltas_by_attr[attr][index] for index in indices)) / denominator)
        if len(per_attr) == len(MACRO3_ATTRS):
            estimates.append(statistics.fmean(per_attr))
    if not estimates:
        return None
    return [base._percentile(estimates, 0.025), base._percentile(estimates, 0.975)]

def compare_models(candidate_name: str, candidate_details: Sequence[Mapping[str, Any]], baseline_name: str, baseline_details: Sequence[Mapping[str, Any]], bootstrap_samples: int=DEFAULT_BOOTSTRAP_SAMPLES, seed: int=DEFAULT_BOOTSTRAP_SEED) -> Dict[str, Any]:
    if len(candidate_details) != len(baseline_details):
        raise ValueError('paired model details have different lengths')
    for (candidate, baseline) in zip(candidate_details, baseline_details):
        if candidate['dish_id'] != baseline['dish_id']:
            raise ValueError('paired model details are not dish-id aligned')
    deltas_by_attr: Dict[str, List[float]] = {}
    ground_truths_by_attr: Dict[str, List[float]] = {}
    attributes: Dict[str, Dict[str, Any]] = {}
    for attr in MACRO3_ATTRS:
        deltas: List[float] = []
        ground_truths: List[float] = []
        wins: List[float] = []
        for (candidate, baseline) in zip(candidate_details, baseline_details):
            candidate_item = candidate['per_attr'][attr]
            baseline_item = baseline['per_attr'][attr]
            ground_truth = float(candidate_item['ground_truth'])
            candidate_error = float(candidate_item['absolute_error']) if candidate['strict_schema_valid'] else ground_truth
            baseline_error = float(baseline_item['absolute_error']) if baseline['strict_schema_valid'] else ground_truth
            deltas.append(candidate_error - baseline_error)
            ground_truths.append(ground_truth)
            wins.append(float(candidate_error < baseline_error))
        relative_delta = 100.0 * sum(deltas) / sum(ground_truths)
        attributes[attr] = {'total_n': len(deltas), 'mae_delta': statistics.fmean(deltas), 'relative_mae_pct_delta': relative_delta, 'candidate_absolute_error_win_rate': statistics.fmean(wins)}
        deltas_by_attr[attr] = deltas
        ground_truths_by_attr[attr] = ground_truths
    macro_delta = statistics.fmean((float(attributes[attr]['relative_mae_pct_delta']) for attr in MACRO3_ATTRS))
    return {'candidate': candidate_name, 'baseline': baseline_name, 'delta_definition': 'candidate - baseline; lower is better', 'bootstrap_protocol': {'samples': bootstrap_samples, 'seed': seed, 'unit': 'dish_id', 'paired_candidate_baseline': True, 'shared_dish_indices_across_attributes': True, 'macro_estimator': 'mean of three attribute ratio-of-sums relative-MAE deltas'}, 'failure_aware_attributes': attributes, 'failure_aware_macro_relative_mae_pct_delta': macro_delta, 'failure_aware_macro_relative_mae_pct_delta_bootstrap_95ci': _bootstrap_macro_relative_ci(deltas_by_attr, ground_truths_by_attr, bootstrap_samples, seed)}

def _parse_prediction_spec(spec: str) -> Tuple[str, str]:
    if '=' in spec:
        (name, path) = spec.split('=', 1)
    else:
        path = spec
        name = Path(path).stem
    if not name.strip() or not path.strip():
        raise ValueError(f'invalid --prediction value: {spec!r}')
    return (name.strip(), path.strip())

def _parse_comparison(spec: str, known: Sequence[str]) -> Tuple[str, str]:
    parts = [part.strip() for part in spec.split(',')]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f'invalid comparison {spec!r}; expected CANDIDATE,BASELINE')
    (candidate, baseline) = parts
    if candidate == baseline:
        raise ValueError('candidate and baseline must differ')
    missing = [name for name in (candidate, baseline) if name not in set(known)]
    if missing:
        raise ValueError(f'comparison references unknown models: {missing}')
    return (candidate, baseline)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--prediction', action='append', required=True, help='NAME=JSONL')
    parser.add_argument('--comparison', action='append', default=[])
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--details-jsonl')
    parser.add_argument('--expected-dishes', type=int, default=DEFAULT_EXPECTED_DISHES)
    parser.add_argument('--bootstrap-samples', type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    parser.add_argument('--seed', type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if len(manifest) != args.expected_dishes:
        raise ValueError(f'fixed-denominator guard expected {args.expected_dishes} dishes, got {len(manifest)}')
    specs = [_parse_prediction_spec(spec) for spec in args.prediction]
    names = [name for (name, _) in specs]
    if len(names) != len(set(names)):
        raise ValueError(f'duplicate model names: {names}')
    comparisons = [_parse_comparison(spec, names) for spec in args.comparison]
    if len(comparisons) != len(set(comparisons)):
        raise ValueError(f'duplicate comparisons: {comparisons}')
    model_metrics: Dict[str, Any] = {}
    model_details: Dict[str, List[Dict[str, Any]]] = {}
    for (name, path) in specs:
        (metrics, details) = evaluate_model(name, path, manifest)
        model_metrics[name] = metrics
        model_details[name] = details
    comparison_metrics = {f'{candidate}_vs_{baseline}': compare_models(candidate, model_details[candidate], baseline, model_details[baseline], args.bootstrap_samples, args.seed) for (candidate, baseline) in comparisons}
    result = {'dataset': {'name': Path(args.manifest).stem, 'manifest': str(Path(args.manifest).resolve()), 'total_dishes': len(manifest), 'active_attributes': list(MACRO3_ATTRS), 'excluded_attributes': ['calories_kcal', 'mass_g'], 'task_label': 'Macro-3 reduced-task stress test', 'orthogonality_claimed': False}, 'metric_notes': {'primary_metric': 'fixed-denominator failure-aware Macro-3 Avg. Relative MAE', 'relative_mae_pct': '100 * sum(abs(pred-gt)) / sum(gt)', 'invalid_policy': 'a response without all three finite, non-negative active predictions uses zero-prediction error for all three active attributes', 'bootstrap': f'{args.bootstrap_samples} paired dish draws with seed {args.seed}; each draw shares indices across all three attributes'}, 'models': model_metrics, 'comparisons': comparison_metrics}
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if args.details_jsonl:
        details_path = Path(args.details_jsonl)
        details_path.parent.mkdir(parents=True, exist_ok=True)
        with details_path.open('w', encoding='utf-8') as handle:
            for name in names:
                for detail in model_details[name]:
                    handle.write(json.dumps(detail, ensure_ascii=False, allow_nan=False) + '\n')
    for (name, metrics) in model_metrics.items():
        print(f"[{name}] n={len(manifest)} parse={metrics['validity']['json_parse_rate']:.2%} complete={metrics['validity']['active_attr_nonnegative_rate']:.2%} Macro-3 RelMAE={metrics['failure_aware']['macro_relative_mae_pct']:.2f}%")
    print(f'Metrics written to {output_path.resolve()}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
