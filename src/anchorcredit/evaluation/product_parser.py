from __future__ import annotations
import json, math, re
from typing import Dict, List, Optional, Tuple, cast

def to_float(x: object) -> Optional[float]:
    """Try parsing an object to a finite float, returning ``None`` on failure."""
    try:
        if isinstance(x, str):
            x = x.strip()
        value = float(x)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None

def to_nonnegative_finite_float(x: object) -> Optional[float]:
    """Parse a finite non-negative numeric value, or return ``None``.

    ``bool`` is rejected even though it is a Python ``int`` subclass.  This
    helper is deliberately stricter than :func:`to_float` and is used by the
    fixed-denominator paper protocol.
    """
    if isinstance(x, bool):
        return None
    value = to_float(x)
    if value is None or not math.isfinite(value) or value < 0.0:
        return None
    return value

def to_binary_fold(x: object) -> Optional[int]:
    """Parse the required binary fold flag without accepting fuzzy values."""
    if isinstance(x, bool):
        return int(x)
    value = to_nonnegative_finite_float(x)
    if value is None or value not in (0.0, 1.0):
        return None
    return int(value)

def _strip_code_fence_lines(text: str) -> str:
    """Remove Markdown code fence lines like ``` and ```json, preserving inner content."""
    return re.sub('(?im)^\\s*```(?:\\w+)?\\s*$', '', text)

def _extract_last_json(text: str) -> Optional[object]:
    """Scan the text and return the LAST valid JSON value (object or array) found at top level."""
    n = len(text)
    last_valid = None
    i = 0
    while i < n:
        ch = text[i]
        if ch in '{[':
            open_ch = ch
            close_ch = '}' if ch == '{' else ']'
            depth = 0
            in_str = False
            escape = False
            j = i
            while j < n:
                c = text[j]
                if in_str:
                    if escape:
                        escape = False
                    elif c == '\\':
                        escape = True
                    elif c == '"':
                        in_str = False
                elif c == '"':
                    in_str = True
                elif c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        candidate = text[i:j + 1]
                        try:
                            parsed = json.loads(candidate)
                            last_valid = parsed
                            i = j
                            break
                        except Exception:
                            break
                j += 1
        i += 1
    return last_valid

def _coerce_to_obj(val: object) -> Optional[Dict[str, object]]:
    """Coerce a parsed JSON value to an object (dict) when possible.
    - If val is a dict -> return it
    - If val is a list and its first element is a dict -> return that dict (common pattern: [ {..} ])
    - Otherwise -> None
    """
    if isinstance(val, dict):
        return cast(Dict[str, object], val)
    if isinstance(val, list) and val:
        first = val[0]
        if isinstance(first, dict):
            return cast(Dict[str, object], first)
    return None

def try_parse_json_with_think_cleanup(s: str) -> Optional[Dict[str, object]]:
    """Robustly parse JSON objects from LLM outputs that may include <think> blocks, code fences, or prose.

    Strategy (in order):
      1) Try parsing the raw string as JSON; accept only object or single-object array.
      2) Strip code-fence lines (``` / ```json) and retry.
      3) Remove <think ...>...</think> blocks, strip fences, and retry.
      4) Extract the first embedded JSON value from the raw string; accept object or single-object array.
      5) Extract the first embedded JSON value from the code-fence-stripped string.
      6) Inspect the content inside each <think>...</think> block: try direct parse and embedded JSON extraction.

    Returns the first object found; otherwise None.
    """
    text_raw = s if isinstance(s, str) else str(s)
    try:
        obj = json.loads(text_raw)
        coerced = _coerce_to_obj(obj)
        if coerced is not None:
            return coerced
    except json.JSONDecodeError:
        pass
    text_nofence = _strip_code_fence_lines(text_raw).strip()
    if text_nofence and text_nofence != text_raw:
        try:
            obj2 = json.loads(text_nofence)
            coerced2 = _coerce_to_obj(obj2)
            if coerced2 is not None:
                return coerced2
        except json.JSONDecodeError:
            pass
    text_no_think = re.sub('(?is)<think\\b[^>]*>.*?</think>', '', text_raw)
    text_no_think = _strip_code_fence_lines(text_no_think).strip()
    if text_no_think:
        try:
            obj3 = json.loads(text_no_think)
            coerced3 = _coerce_to_obj(obj3)
            if coerced3 is not None:
                return coerced3
        except json.JSONDecodeError:
            pass
    embedded_raw = _extract_last_json(text_raw)
    coerced_emb_raw = _coerce_to_obj(embedded_raw) if embedded_raw is not None else None
    if coerced_emb_raw is not None:
        return coerced_emb_raw
    embedded_nofence = _extract_last_json(text_nofence)
    coerced_emb_nofence = _coerce_to_obj(embedded_nofence) if embedded_nofence is not None else None
    if coerced_emb_nofence is not None:
        return coerced_emb_nofence
    for m in re.finditer('(?is)<think\\b[^>]*>(.*?)</think>', text_raw):
        think_body = m.group(1) or ''
        tb_clean = _strip_code_fence_lines(think_body).strip()
        if not tb_clean:
            continue
        try:
            obj_t = json.loads(tb_clean)
            coerced_t = _coerce_to_obj(obj_t)
            if coerced_t is not None:
                return coerced_t
        except json.JSONDecodeError:
            pass
        embedded_t = _extract_last_json(tb_clean)
        coerced_emb_t = _coerce_to_obj(embedded_t) if embedded_t is not None else None
        if coerced_emb_t is not None:
            return coerced_emb_t
    return None
