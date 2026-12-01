"""Output-anchor alignment and reasoning segmentation. See NOTICE."""
import codecs
import json
import logging
import re
import torch
logger = logging.getLogger(__name__)
SENTENCE_END_TOKENS = {'。', '．', '！', '!', '？', '?'}

def _json_value_content_span(text, field):
    """Return the last JSON value's content span for ``field``.

    ``find_dim_spans`` originally used a scalar-only regular expression.  That
    expression truncated multi-word strings and could not anchor JSON arrays,
    which are both required by the Product8k season/festival extension.  Use
    Python's JSON decoder to identify the complete literal while retaining the
    source character offsets needed for token attribution.

    Quotes around a scalar string and brackets around an array are excluded so
    punctuation does not become the attribute-value anchor.  The contents of a
    non-empty array remain one contiguous span; this preserves every label
    token (and its multiplicity) without changing the downstream span API.
    """
    key_pattern = re.compile(f'"{re.escape(field)}"\\s*:\\s*')
    decoder = json.JSONDecoder()
    for match in reversed(list(key_pattern.finditer(text))):
        literal_start = match.end()
        try:
            (value, consumed) = decoder.raw_decode(text[literal_start:])
        except (json.JSONDecodeError, TypeError):
            continue
        literal_end = literal_start + consumed
        if isinstance(value, str):
            (start, end) = (literal_start + 1, literal_end - 1)
        elif isinstance(value, list):
            (start, end) = (literal_start + 1, literal_end - 1)
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
        else:
            (start, end) = (literal_start, literal_end)
        if start < end:
            return (start, end)
    return None

def _slow_decode_offsets(tokenizer, token_ids, text, skip_special_tokens=False):
    """Align a slow tokenizer's actual decoded prefixes, without changing IDs.

    Only the prefix shared with the full decode is committed; this handles
    byte-fallback pieces whose partial Unicode decode is a replacement char.
    Pieces completing one character share its span. Nonmonotonic boundaries
    fail closed rather than shifting credit to an unrelated token.
    """
    boundaries = [0]
    for end in range(1, len(token_ids) + 1):
        prefix = tokenizer.decode(token_ids[:end], skip_special_tokens=skip_special_tokens)
        if text.startswith(prefix):
            length = len(prefix)
        else:
            (lo, hi) = (0, min(len(prefix), len(text)))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if text.startswith(prefix[:mid]):
                    lo = mid
                else:
                    hi = mid - 1
            length = lo
        if length < boundaries[-1]:
            return None
        boundaries.append(length)
    if boundaries[-1] != len(text):
        return None
    offsets = list(zip(boundaries[:-1], boundaries[1:]))
    next_end = len(text)
    for index in range(len(offsets) - 1, -1, -1):
        (start, end) = offsets[index]
        if start == end:
            offsets[index] = (start, next_end)
        else:
            next_end = end
    return offsets

def _bytelevel_original_offsets(tokenizer, token_ids, text):
    """Linear-time offsets for original ByteLevel IDs, verified against decode."""
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None or backend.decoder is None:
        return None
    state = json.loads(backend.decoder.__getstate__())
    if state.get('type') != 'ByteLevel':
        return None
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = [byte for byte in range(256) if byte not in visible]
    inverse = {chr(byte): byte for byte in visible}
    inverse.update({chr(256 + index): byte for (index, byte) in enumerate(missing)})
    special = set(tokenizer.all_special_ids)
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    (pieces, boundaries) = ([], [0])
    for (token_id, token) in zip(token_ids, tokenizer.convert_ids_to_tokens(token_ids)):
        raw = b'' if token_id in special else b''.join((bytes([inverse[char]]) if char in inverse else char.encode('utf-8') for char in token))
        piece = decoder.decode(raw, final=False)
        pieces.append(piece)
        boundaries.append(boundaries[-1] + len(piece))
    tail = decoder.decode(b'', final=True)
    pieces.append(tail)
    boundaries[-1] += len(tail)
    if ''.join(pieces) != text:
        return None
    offsets = list(zip(boundaries[:-1], boundaries[1:]))
    next_end = len(text)
    for index in range(len(offsets) - 1, -1, -1):
        (start, end) = offsets[index]
        if start == end:
            offsets[index] = (start, next_end)
        else:
            next_end = end
    return offsets

def find_dim_spans(input_ids_row, response_start, response_len, tokenizer, attr_fields):
    """Find token spans of attribute values in response JSON output.

    Reuses the regex + offset_mapping approach from capacity_validation_real.py.

    Args:
        input_ids_row: 1D tensor of token IDs for a single sample
        response_start: index of first response token (absolute position)
        response_len: number of response tokens
        tokenizer: HuggingFace tokenizer
        attr_fields: list of JSON field names to locate

    Returns:
        dict[field_name, (start, end)] with absolute token positions, or None on failure.
    """
    response_ids = input_ids_row[response_start:response_start + response_len].tolist()
    response_text = tokenizer.decode(response_ids, skip_special_tokens=False)
    try:
        enc = tokenizer(response_text, return_offsets_mapping=True, add_special_tokens=False)
    except NotImplementedError:
        enc = tokenizer(response_text, add_special_tokens=False)
    reencoded_ids = enc.get('input_ids')
    offsets = enc.get('offset_mapping')
    direct_offsets = offsets is None and (not getattr(tokenizer, 'is_fast', False)) or reencoded_ids != response_ids
    if direct_offsets:
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        offsets = _bytelevel_original_offsets(tokenizer, response_ids, response_text)
        if offsets is None:
            offsets = _slow_decode_offsets(tokenizer, response_ids, response_text, skip_special_tokens=True)
    if not direct_offsets and reencoded_ids != response_ids or offsets is None or len(offsets) != response_len:
        logger.warning('Skipping JSON field attribution because response tokenization is not round-trip stable (original=%d, reencoded=%d)', response_len, len(reencoded_ids) if reencoded_ids is not None else -1)
        return None
    dim_spans = {}
    for field in attr_fields:
        value_span = _json_value_content_span(response_text, field)
        if value_span is None:
            continue
        (value_start_char, value_end_char) = value_span
        tok_start = None
        tok_end = None
        for (i, (s, e)) in enumerate(offsets):
            if tok_start is None and s <= value_start_char < e:
                tok_start = i
            if s < value_end_char <= e:
                tok_end = i + 1
        if tok_start is None or tok_end is None:
            continue
        if tok_end > response_len:
            continue
        dim_spans[field] = (response_start + tok_start, response_start + tok_end)
    if not dim_spans:
        return None
    return dim_spans

@torch.no_grad()
def build_attribute_anchor_mask(input_ids, response_mask, tokenizer, attr_groups):
    """Locate all structured attribute-value token positions before an AC prepass.

    The returned ``[B, T]`` mask is deliberately group-agnostic.  The normal
    attribution path reparses the same spans after the forward to retain the
    field-to-attribute mapping; the sparse attention backend only needs to know
    which query rows must be exported.
    """
    (batch_size, seq_len) = input_ids.shape
    if response_mask.shape != input_ids.shape:
        raise ValueError(f'response_mask must align with input_ids for sparse capture: {tuple(response_mask.shape)} vs {tuple(input_ids.shape)}')
    response_starts = response_mask.long().argmax(dim=1)
    response_lens = response_mask.long().sum(dim=1)
    attr_fields = [field for (_label, _reward_key, fields) in attr_groups for field in fields]
    anchor_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=input_ids.device)
    for batch_idx in range(batch_size):
        response_len = int(response_lens[batch_idx].item())
        if response_len < 1:
            continue
        spans = find_dim_spans(input_ids[batch_idx], int(response_starts[batch_idx].item()), response_len, tokenizer, attr_fields)
        if not spans:
            continue
        for (start, end) in spans.values():
            start = max(0, min(int(start), seq_len))
            end = max(start, min(int(end), seq_len))
            anchor_mask[batch_idx, start:end] = True
    return anchor_mask

def find_prefix_before_json_range(input_ids_row, tokenizer, response_start, response_len, dim_spans):
    """Return the complete semantic response prefix before the final JSON."""
    if not dim_spans:
        return None
    earliest_value_abs = min((start for (start, _end) in dim_spans.values()))
    earliest_value_rel = int(earliest_value_abs) - int(response_start)
    if earliest_value_rel <= 0 or earliest_value_rel >= response_len:
        return None
    response_ids = input_ids_row[response_start:response_start + response_len].tolist()
    for token_idx in range(earliest_value_rel - 1, -1, -1):
        if '{' in tokenizer.decode([response_ids[token_idx]], skip_special_tokens=False):
            return (0, token_idx)
    return (0, earliest_value_rel)

def split_sentences(token_texts):
    """Split CoT token sequence into sentences by sentence-ending punctuation.

    Reuses the logic from sentence_attribution.py.

    Args:
        token_texts: list of decoded token strings

    Returns:
        list of (start, end) token index ranges (CoT-relative).
    """
    sentences = []
    current = []
    for (i, text) in enumerate(token_texts):
        current.append(i)
        stripped = text.strip()
        should_split = False
        if stripped in SENTENCE_END_TOKENS:
            should_split = True
        elif stripped == '.':
            if len(current) >= 2:
                prev = token_texts[current[-2]].strip()
                should_split = not prev.isdigit()
            else:
                should_split = True
        elif stripped.endswith('.') and len(stripped) > 1:
            if not stripped[:-1].replace('-', '').isdigit():
                should_split = True
        elif any((stripped.endswith(c) for c in SENTENCE_END_TOKENS if c != '.')) and len(stripped) > 1:
            should_split = True
        elif '\n\n' in text:
            should_split = True
        if should_split:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return [(s[0], s[-1] + 1) for s in sentences if len(s) > 0]
