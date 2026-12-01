"""Sparse Hugging Face attention capture for AttrCredit.

The normal Hugging Face ``output_attentions=True`` path switches full-attention
layers to eager attention and materializes ``[B, H, T, T]`` probabilities.  For
AttrCredit we only need rows whose query positions are structured attribute
values.  This module temporarily wraps the model's existing efficient attention
interface, leaves the original FlashAttention/SDPA forward unchanged, and
recomputes only those query rows from the post-RoPE Q/K tensors passed to the
interface.

The capture is exact up to normal backend floating-point differences: it uses
the same Q, K, scaling, causal order, padding mask, and FP32 softmax as the eager
reference.  Unsupported layouts return no result so the caller can fall back to
the historical eager prepass.
"""
from __future__ import annotations
import contextlib
import logging
from dataclasses import dataclass
from typing import Iterable, Optional
import torch
logger = logging.getLogger(__name__)

@dataclass
class SparseAttentionRows:
    """Layer-averaged attention rows for structured attribute anchors.

    Attributes:
        rows: Tensor shaped ``[B, H, M, T]``. ``M`` is the maximum number of
            attribute-value tokens in a sample in this micro-batch.
        query_positions: Absolute token positions shaped ``[B, M]``.
        query_mask: Whether each padded query position is real, shaped ``[B, M]``.
        layer_count: Number of full-attention layers accumulated.
    """
    rows: torch.Tensor
    query_positions: torch.Tensor
    query_mask: torch.Tensor
    layer_count: int

def _padded_query_positions(anchor_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a ``[B, T]`` anchor mask into padded positions and a validity mask."""
    if anchor_mask.ndim != 2:
        raise ValueError(f'anchor_mask must be [B, T], got {tuple(anchor_mask.shape)}')
    (batch_size, seq_len) = anchor_mask.shape
    counts = anchor_mask.to(torch.long).sum(dim=-1)
    max_queries = int(counts.max().item()) if batch_size else 0
    if max_queries == 0:
        empty = torch.empty(batch_size, 0, dtype=torch.long, device=anchor_mask.device)
        return (empty, empty.to(torch.bool))
    positions = torch.arange(seq_len, device=anchor_mask.device).expand(batch_size, -1)
    padded = positions.masked_fill(~anchor_mask.bool(), seq_len).sort(dim=-1).values[:, :max_queries]
    valid = padded < seq_len
    return (padded.masked_fill(~valid, 0), valid)

def compute_sparse_attention_rows(query: torch.Tensor, key: torch.Tensor, anchor_mask: torch.Tensor, key_mask: torch.Tensor, scaling: float, cu_seqlens: Optional[torch.Tensor]=None, sliding_window: Optional[int]=None, attention_mask: Optional[torch.Tensor]=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute only anchor-query attention rows from post-RoPE Q/K.

    ``query`` and ``key`` use the Hugging Face attention-interface layout
    ``[B, H, T, D]``. Grouped-query attention is handled without explicitly
    repeating the full key tensor.
    """
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError(f'expected 4D Q/K, got {query.ndim}D/{key.ndim}D')
    (batch_size, query_heads, seq_len, head_dim) = query.shape
    (key_batch, key_heads, key_len, key_dim) = key.shape
    if (key_batch, key_len, key_dim) != (batch_size, seq_len, head_dim):
        raise ValueError(f'sparse capture only supports no-cache self attention with matching Q/K lengths; Q={tuple(query.shape)}, K={tuple(key.shape)}')
    if anchor_mask.shape != (batch_size, seq_len) or key_mask.shape != (batch_size, seq_len):
        raise ValueError(f'mask/Q shape mismatch: anchor={tuple(anchor_mask.shape)}, key={tuple(key_mask.shape)}, Q={tuple(query.shape)}')
    if query_heads % key_heads != 0:
        raise ValueError(f'query heads {query_heads} are not divisible by key heads {key_heads}')
    (query_positions, query_mask) = _padded_query_positions(anchor_mask)
    max_queries = query_positions.shape[-1]
    if max_queries == 0:
        rows = query.new_zeros(batch_size, query_heads, 0, seq_len)
        return (rows, query_positions, query_mask)
    gather_index = query_positions[:, None, :, None].expand(batch_size, query_heads, max_queries, head_dim)
    query_rows = torch.gather(query, dim=2, index=gather_index)
    groups = query_heads // key_heads
    if groups == 1:
        scores = torch.matmul(query_rows, key.transpose(-2, -1))
    else:
        grouped_query = query_rows.reshape(batch_size, key_heads, groups, max_queries, head_dim)
        scores = torch.matmul(grouped_query, key[:, :, None].transpose(-2, -1))
        scores = scores.reshape(batch_size, query_heads, max_queries, seq_len)
    scores = scores * scaling
    key_positions = torch.arange(seq_len, device=query.device)
    causal = key_positions[None, None, :] <= query_positions[:, :, None]
    allowed = causal & key_mask.bool()[:, None, :] & query_mask[:, :, None]
    if sliding_window is not None:
        if sliding_window <= 0:
            raise ValueError('sliding_window must be positive')
        allowed = allowed & (key_positions[None, None, :] > query_positions[:, :, None] - sliding_window)
    if attention_mask is not None and attention_mask.ndim == 4:
        if attention_mask.shape[-2:] != (seq_len, seq_len):
            raise ValueError('unsupported HF attention mask query/key dimensions')
        expanded_mask = attention_mask.expand(batch_size, query_heads, seq_len, seq_len)
        selected_mask = torch.gather(expanded_mask, 2, query_positions[:, None, :, None].expand(batch_size, query_heads, max_queries, seq_len))
        if selected_mask.dtype == torch.bool:
            scores = scores.masked_fill(~selected_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + selected_mask.to(scores.dtype)
    if cu_seqlens is not None:
        block_ids = torch.zeros(seq_len, dtype=torch.long, device=query.device)
        cu = cu_seqlens.to(device=query.device)
        for block_idx in range(len(cu) - 1):
            block_ids[int(cu[block_idx].item()):int(cu[block_idx + 1].item())] = block_idx
        query_blocks = block_ids[query_positions]
        same_block = block_ids[None, None, :] == query_blocks[:, :, None]
        allowed &= same_block
    scores = scores.masked_fill(~allowed[:, None], torch.finfo(scores.dtype).min)
    rows = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    rows = rows * query_mask[:, None, :, None].to(rows.dtype)
    return (rows, query_positions, query_mask)

def slice_sparse_attention_rows(sparse: SparseAttentionRows, start: int, end: int) -> SparseAttentionRows:
    """Slice one sample from a packed sparse-attention result.

    Megatron packs a micro-batch into one sequence before the attention hooks
    run.  AttrCredit is applied after unpacking, so anchor positions must be
    selected for the sample, rebased to zero, and key columns sliced to the
    same sample interval.
    """
    if sparse.rows.shape[0] != 1:
        raise ValueError(f'packed sparse attention must have batch size 1, got {tuple(sparse.rows.shape)}')
    valid = sparse.query_mask[0] & (sparse.query_positions[0] >= start) & (sparse.query_positions[0] < end)
    positions = sparse.query_positions[:, valid] - start
    query_mask = sparse.query_mask[:, valid]
    rows = sparse.rows[:, :, valid, start:end]
    return SparseAttentionRows(rows=rows, query_positions=positions, query_mask=query_mask, layer_count=sparse.layer_count)

class _SparseAttentionAccumulator:

    def __init__(self, anchor_mask: torch.Tensor, key_mask: torch.Tensor):
        self.anchor_mask = anchor_mask.bool()
        self.key_mask = key_mask.bool()
        self.sum_rows: Optional[torch.Tensor] = None
        self.query_positions: Optional[torch.Tensor] = None
        self.query_mask: Optional[torch.Tensor] = None
        self.layer_count = 0
        self._captured_modules: set[int] = set()
        self.errors: list[str] = []

    def add(self, module, query: torch.Tensor, key: torch.Tensor, scaling: float, dropout: float, sliding_window=None, attention_mask=None) -> None:
        if query.ndim != 4 or query.shape[0] != self.anchor_mask.shape[0] or query.shape[2] != self.anchor_mask.shape[1]:
            return
        module_id = id(module)
        if module_id in self._captured_modules:
            return
        if dropout:
            self.errors.append('non-zero attention dropout is not supported by exact sparse capture')
            return
        try:
            (rows, positions, valid) = compute_sparse_attention_rows(query=query, key=key, anchor_mask=self.anchor_mask, key_mask=self.key_mask, scaling=scaling, sliding_window=sliding_window, attention_mask=attention_mask)
        except (RuntimeError, ValueError) as exc:
            self.errors.append(str(exc))
            return
        self._captured_modules.add(module_id)
        if self.sum_rows is None:
            self.sum_rows = rows.clone()
            self.query_positions = positions
            self.query_mask = valid
        else:
            if rows.shape != self.sum_rows.shape:
                self.errors.append(f'attention row shape changed across layers: {tuple(self.sum_rows.shape)} -> {tuple(rows.shape)}')
                return
            self.sum_rows.add_(rows)
        self.layer_count += 1

    def finalize(self) -> Optional[SparseAttentionRows]:
        if self.sum_rows is None or self.layer_count == 0:
            return None
        return SparseAttentionRows(rows=self.sum_rows / self.layer_count, query_positions=self.query_positions, query_mask=self.query_mask, layer_count=self.layer_count)

@contextlib.contextmanager
def capture_sparse_attention_rows(model, anchor_mask: torch.Tensor, key_mask: torch.Tensor,
                                  *, allowed_modules: set[int] | None = None):
    """Temporarily wrap active HF attention interfaces and capture sparse rows.

    The model configuration remains unchanged, so causal-mask construction and
    the efficient backend are exactly those of the normal forward. The wrapper
    calls the original interface first and only adds a no-grad Q/K row replay.
    VLM callers can pass the identities of language attention modules to
    exclude vision attention from the shared attention registry.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    accumulator = _SparseAttentionAccumulator(anchor_mask=anchor_mask, key_mask=key_mask)
    implementations = set()
    seen_configs = set()
    for module in model.modules():
        config = getattr(module, 'config', None)
        if config is None or id(config) in seen_configs:
            continue
        seen_configs.add(id(config))
        implementation = getattr(config, '_attn_implementation', None)
        if isinstance(implementation, str) and implementation != 'eager' and (implementation in ALL_ATTENTION_FUNCTIONS):
            implementations.add(implementation)
    local_mapping = getattr(ALL_ATTENTION_FUNCTIONS, '_local_mapping', {})
    previous_local = {key: local_mapping.get(key) for key in implementations if key in local_mapping}
    wrapped_keys = []
    try:
        for implementation in implementations:
            original = ALL_ATTENTION_FUNCTIONS[implementation]

            def wrapped_attention(module, query, key, value, attention_mask, *args, _original=original, **kwargs):
                output = _original(module, query, key, value, attention_mask, *args, **kwargs)
                if allowed_modules is None or id(module) in allowed_modules:
                    with torch.no_grad():
                        accumulator.add(module=module, query=query, key=key, scaling=kwargs.get('scaling', getattr(module, 'scaling', query.shape[-1] ** (-0.5))), dropout=float(kwargs.get('dropout', 0.0)), sliding_window=kwargs.get('sliding_window', getattr(module, 'sliding_window', None)), attention_mask=attention_mask)
                return output
            ALL_ATTENTION_FUNCTIONS[implementation] = wrapped_attention
            wrapped_keys.append(implementation)
        yield accumulator
    finally:
        for implementation in wrapped_keys:
            if implementation in previous_local:
                ALL_ATTENTION_FUNCTIONS[implementation] = previous_local[implementation]
            else:
                try:
                    del ALL_ATTENTION_FUNCTIONS[implementation]
                except KeyError:
                    pass

def sparse_capture_metrics(result: Optional[SparseAttentionRows], errors: Iterable[str]) -> dict[str, float]:
    """Return reduction-safe diagnostics for a sparse prepass micro-batch."""
    error_list = list(errors)
    if result is None:
        return {'attn_credit/sparse_capture_layers': 0.0, 'attn_credit/sparse_capture_failed': 1.0, 'attn_credit/sparse_capture_errors': float(len(error_list))}
    (batch_size, heads, anchors, seq_len) = result.rows.shape
    return {'attn_credit/sparse_capture_layers': float(result.layer_count), 'attn_credit/sparse_capture_failed': 0.0, 'attn_credit/sparse_capture_errors': float(len(error_list)), 'attn_credit/sparse_capture_anchor_tokens': float(result.query_mask.sum().item()), 'attn_credit/sparse_capture_exported_numel': float(batch_size * heads * anchors * seq_len)}

@torch.no_grad()
def compare_sparse_to_dense_rows(sparse: SparseAttentionRows, dense_attentions) -> dict[str, float]:
    """Compare sparse rows against the historical eager attention reference."""
    dense_layers = [layer for layer in dense_attentions if layer is not None]
    (batch_size, heads, max_queries, seq_len) = sparse.rows.shape
    diagnostics = {'attn_credit/sparse_verify_available': 0.0, 'attn_credit/sparse_verify_dense_layers': float(len(dense_layers)), 'attn_credit/sparse_verify_valid_queries': float(sparse.query_mask.sum().item()), 'attn_credit/sparse_verify_sparse_batch': float(batch_size), 'attn_credit/sparse_verify_sparse_heads': float(heads), 'attn_credit/sparse_verify_sparse_query_slots': float(max_queries), 'attn_credit/sparse_verify_sparse_seq_len': float(seq_len)}
    if not dense_layers:
        return diagnostics
    dense = dense_layers[0].clone()
    for layer in dense_layers[1:]:
        dense.add_(layer)
    dense.div_(len(dense_layers))
    diagnostics.update({'attn_credit/sparse_verify_dense_ndim': float(dense.ndim), 'attn_credit/sparse_verify_dense_batch': float(dense.shape[0]), 'attn_credit/sparse_verify_dense_heads': float(dense.shape[1]) if dense.ndim > 1 else -1.0, 'attn_credit/sparse_verify_dense_seq_len': float(dense.shape[-1])})
    if dense.ndim != 4 or dense.shape[:2] != sparse.rows.shape[:2] or dense.shape[-1] != sparse.rows.shape[-1]:
        return diagnostics
    gather_index = sparse.query_positions[:, None, :, None].expand(batch_size, heads, max_queries, seq_len)
    reference = torch.gather(dense, dim=2, index=gather_index)
    valid = sparse.query_mask[:, None, :, None].expand_as(reference)
    if not bool(valid.any().item()):
        return diagnostics
    difference = (sparse.rows.float() - reference.float()).abs()[valid]
    sparse_top = sparse.rows.float().argmax(dim=-1)
    dense_top = reference.float().argmax(dim=-1)
    top_valid = sparse.query_mask[:, None, :].expand_as(sparse_top)
    top1_agreement = (sparse_top[top_valid] == dense_top[top_valid]).float().mean()
    diagnostics.update({'attn_credit/sparse_verify_available': 1.0, 'attn_credit/sparse_verify_abs_mean': float(difference.mean().item()), 'attn_credit/sparse_verify_abs_max': float(difference.max().item()), 'attn_credit/sparse_verify_top1_agreement': float(top1_agreement.item())})
    return diagnostics
