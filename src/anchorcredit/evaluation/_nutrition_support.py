from __future__ import annotations
import json, math, re, statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
GROUND_TRUTH_ALIASES: Mapping[str, Tuple[str, ...]] = {'calories_kcal': ('calories_kcal', 'calories', 'total_calories'), 'mass_g': ('mass_g', 'mass', 'total_mass'), 'fat_g': ('fat_g', 'fat', 'total_fat'), 'carb_g': ('carb_g', 'carb', 'carbs', 'total_carb'), 'protein_g': ('protein_g', 'protein', 'total_protein')}
THINK_END_PATTERN = re.compile('</(?:think|thinking)>', re.IGNORECASE)
_MAX_JSON_INTEGER_DIGITS = 4300

def _parse_bounded_int(value: str) -> int:
    """Parse generated integers without disabling Python's safety limit."""
    if len(value.lstrip('-')) > _MAX_JSON_INTEGER_DIGITS:
        raise ValueError('generated JSON integer exceeds the safe digit limit')
    return int(value)

def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and (not isinstance(value, bool)) and math.isfinite(float(value))

def _percentile(values: Sequence[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)

def _summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """Return compact distribution statistics for a numeric sequence."""
    if not values:
        return {'n': 0, 'mean': None, 'p50': None, 'p90': None, 'p95': None, 'max': None}
    return {'n': len(values), 'mean': statistics.fmean(values), 'p50': _percentile(values, 0.5), 'p90': _percentile(values, 0.9), 'p95': _percentile(values, 0.95), 'max': max(values)}

def _extract_last_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Return the last balanced JSON object in final-answer text.

    If a thinking terminator exists, only text after the last terminator is
    considered.  This prevents JSON snippets inside reasoning from being
    mistaken for the final prediction.
    """
    matches = list(THINK_END_PATTERN.finditer(text))
    search_text = text[matches[-1].end():] if matches else text
    candidates: List[Dict[str, Any]] = []
    for (start, char) in enumerate(search_text):
        if char != '{':
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(search_text)):
            current = search_text[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == '\\':
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == '{':
                depth += 1
            elif current == '}':
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(search_text[start:end + 1], parse_int=_parse_bounded_int)
                    except (TypeError, ValueError):
                        break
                    if isinstance(parsed, dict):
                        candidates.append(parsed)
                    break
    return candidates[-1] if candidates else None

def _parse_json_object(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value, parse_int=_parse_bounded_int)
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for (line_number, line) in enumerate(handle, 1):
            if not line.strip():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f'{path}:{line_number} is not a JSON object')
            rows.append(parsed)
    return rows

def _prediction_from_row(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if 'full_text' in row:
        return _extract_last_json_object(str(row.get('full_text') or ''))
    for key in ('prediction', 'answer_json', 'parsed_answer', 'output'):
        parsed = _parse_json_object(row.get(key))
        if parsed is not None:
            return parsed
    per_attr = row.get('per_attr')
    if isinstance(per_attr, dict):
        return {attr: item.get('pred') for (attr, item) in per_attr.items() if isinstance(item, dict) and 'pred' in item}
    return None

def _resolve_prediction_rows(rows: Sequence[Mapping[str, Any]], manifest: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    dish_ids = {str(item['dish_id']) for item in manifest}
    by_index = {int(item['index']): str(item['dish_id']) for item in manifest}
    resolved: Dict[str, Mapping[str, Any]] = {}
    extras: List[str] = []
    for (row_number, row) in enumerate(rows):
        raw_dish_id = row.get('dish_id')
        if raw_dish_id is not None and str(raw_dish_id).strip():
            dish_id = str(raw_dish_id).strip()
        else:
            raw_index = row.get('dataset_index', row.get('idx', row_number))
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'prediction row {row_number} has invalid idx: {raw_index!r}') from exc
            if index not in by_index:
                extras.append(f'idx={index}')
                continue
            dish_id = by_index[index]
        if dish_id not in dish_ids:
            extras.append(dish_id)
            continue
        if dish_id in resolved:
            raise ValueError(f'duplicate prediction for dish_id: {dish_id}')
        resolved[dish_id] = row
    if extras:
        preview = ', '.join(extras[:5])
        raise ValueError(f'predictions contain {len(extras)} rows outside the manifest: {preview}')
    return resolved

def _completion_tokens(row: Optional[Mapping[str, Any]]) -> Optional[float]:
    if row is None:
        return None
    for key in ('completion_tokens', 'output_tokens', 'num_output_tokens', 'response_tokens'):
        value = row.get(key)
        if _is_finite_number(value) and float(value) >= 0:
            return float(value)
    token_ids = row.get('token_ids')
    if isinstance(token_ids, list):
        return float(len(token_ids))
    return None

def _nutrition_reward(prediction: Optional[float], ground_truth: float) -> float:
    if prediction is None:
        return 0.0
    if ground_truth == 0.0:
        return 1.0 if prediction == 0.0 else 0.0
    if prediction == 0.0:
        return 0.0
    return max(0.0, 1.0 - abs(math.log2(prediction / ground_truth)))

def _within_factor_two(prediction: Optional[float], ground_truth: float) -> bool:
    if prediction is None:
        return False
    if ground_truth == 0.0:
        return prediction == 0.0
    return 0.5 <= prediction / ground_truth <= 2.0
