"""Formal sentence routing path, without experimental control variants."""
from __future__ import annotations

import torch

from .anchors import find_prefix_before_json_range, find_dim_spans, split_sentences
from .attention import SparseAttentionRows


def select_components(shares: dict[int, float], threshold: float = 0.5) -> list[int]:
    """Select above-uniform components before the first largest adjacent gap."""
    count = len(shares)
    if count < 2:
        return []
    ranked = sorted(shares, key=shares.get, reverse=True)
    gaps = [shares[a] - shares[b] for a, b in zip(ranked, ranked[1:])]
    largest = max(gaps)
    if count * largest < threshold:
        return []
    boundary = gaps.index(largest) + 1
    return [k for k in ranked[:boundary] if shares[k] > 1.0 / count]


@torch.no_grad()
def route_credit(
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    attentions: tuple | torch.Tensor | SparseAttentionRows,
    tokenizer,
    components: list,
    component_advantages: torch.Tensor,
    fallback_credit: torch.Tensor,
    *,
    min_reasoning_tokens: int = 10,
    gap_threshold: float = 0.5,
) -> torch.Tensor:
    """Return pre-final-whitening credit on next-token loss indices [B,T-1].

    ``components`` contains (label, reward keys, JSON field names) tuples.
    Component advantages must already be calibrated over the complete update
    batch. Input position p maps to loss position p-1. This function does not
    mutate its fallback input; unknown or ineligible reasoning keeps fallback.
    """
    batch, length = input_ids.shape
    if response_mask.shape != input_ids.shape or fallback_credit.shape != (batch, length - 1):
        raise ValueError('Masks use [B,T]; credit uses next-token loss shape [B,T-1]')
    if component_advantages.shape != (batch, len(components)):
        raise ValueError('Component advantages must have shape [B,K]')
    credit = fallback_credit.clone()
    sparse = attentions if isinstance(attentions, SparseAttentionRows) else None
    if sparse is not None:
        average = sparse.rows
    else:
        layers = [attentions] if isinstance(attentions, torch.Tensor) else [a for a in attentions if a is not None]
        if not layers:
            return credit
        average = sum(layers[1:], layers[0]) / len(layers)
    fields = [field for _, _, names in components for field in names]
    for b in range(batch):
        start = int(response_mask[b].long().argmax())
        size = int(response_mask[b].sum())
        if size < 2:
            continue
        spans = find_dim_spans(input_ids[b], start, size, tokenizer, fields)
        if not spans:
            continue
        positions = [[p for name in names if name in spans for p in range(*spans[name])]
                     for _, _, names in components]
        for k, indices in enumerate(positions):
            if torch.isnan(component_advantages[b, k]):
                continue
            for p in indices:
                if 0 < p < length:
                    credit[b, p - 1] = component_advantages[b, k]
        reasoning = find_prefix_before_json_range(input_ids[b], tokenizer, start, size, spans)
        if reasoning is None or reasoning[1] - reasoning[0] < min_reasoning_tokens:
            continue
        left, right = start + reasoning[0], start + reasoning[1]
        lookup = None
        if sparse is not None:
            lookup = {int(p): j for j, (p, valid) in enumerate(zip(
                sparse.query_positions[b].tolist(), sparse.query_mask[b].tolist())) if valid}
            positions = [[p for p in indices if p in lookup] for indices in positions]
        valid = [k for k, indices in enumerate(positions) if indices]
        if len(valid) < 2:
            continue
        valid = [k for k in valid if not torch.isnan(component_advantages[b, k])]
        if not valid:
            continue
        scores = {}
        for k in valid:
            if lookup is not None:
                scores[k] = average[b, :, [lookup[p] for p in positions[k]], left:right].mean((0, 1))
            elif average.ndim == 3:
                scores[k] = average[b, positions[k], left:right].mean(0)
            else:
                scores[k] = average[b, :, positions[k], left:right].mean((0, 1))
        tokens = [tokenizer.decode([tid]) for tid in input_ids[b, left:right].tolist()]
        for s, e in split_sentences(tokens):
            if all(not token.strip() for token in tokens[s:e]):
                continue
            means = {k: scores[k][s:e].mean().item() for k in valid}
            if max(means.values()) < 1e-8 or sum(means.values()) <= 0:
                continue
            shares = {k: value / sum(means.values()) for k, value in means.items()}
            eligible = select_components(shares, gap_threshold)
            if not eligible:
                continue
            values = [component_advantages[b, k].item() for k in eligible]
            conflict = any(v > 0 for v in values) and any(v < 0 for v in values)
            value = values[0] if conflict else sum(values) / len(values)
            lo, hi = max(left + s - 1, 0), min(left + e - 1, length - 1)
            credit[b, lo:hi] = value
    return credit
