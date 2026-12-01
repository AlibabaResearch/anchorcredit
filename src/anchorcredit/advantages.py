"""Group-relative advantages and update-batch calibration."""
from __future__ import annotations

import torch

from .normalization import masked_whiten


def group_standardize(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Standardize one reward column, preserving missing (NaN) rewards."""
    if rewards.ndim != 1 or group_size < 2 or rewards.numel() % group_size:
        raise ValueError('Expected a reward vector containing complete groups of at least two responses')
    values = rewards.float().view(-1, group_size)
    count = (~torch.isnan(values)).sum(1, keepdim=True)
    mean = torch.nanmean(values, 1, keepdim=True)
    var = torch.nansum((values - mean) ** 2, 1, keepdim=True) / (count - 1).clamp(min=1)
    return ((values - mean) / (var.sqrt() + 1e-6)).reshape(-1)


def component_advantages(
    rewards: dict[str, torch.Tensor],
    component_reward_keys: list[list[str]],
    group_size: int,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Normalize reward keys, merge within components, then length-weight whiten.

    ``loss_mask`` is [B,T-1] over the complete update batch, not a local actor
    microbatch. Dimensions may combine several reward keys. Missing keys follow
    the source implementation's zero-column fallback.
    """
    if not rewards:
        raise ValueError('At least one reward column is required')
    normalized = {key: group_standardize(value, group_size) for key, value in rewards.items()}
    columns = []
    for keys in component_reward_keys:
        selected = [normalized[key] for key in keys if key in normalized]
        columns.append((selected[0] if len(selected) == 1 else torch.stack(selected, 1).nanmean(1))
                       if selected else torch.zeros_like(next(iter(normalized.values()))))
    values = torch.stack(columns, 1)
    if loss_mask.ndim != 2 or loss_mask.shape[0] != values.shape[0]:
        raise ValueError('Loss mask and reward batch sizes differ')
    lengths = loss_mask.sum(1).float()
    for k in range(values.shape[1]):
        column = values[:, k]
        valid = ~torch.isnan(column)
        if valid.sum() > 1:
            weights = lengths * valid.float()
            filled = torch.where(valid, column, torch.zeros_like(column))
            mean = (filled * weights).sum() / weights.sum()
            var = (((filled - mean) ** 2) * weights).sum() / weights.sum()
            values[:, k] = (column - mean) * torch.rsqrt(var + 1e-8)
    return values


def response_credit(total_rewards: torch.Tensor, group_size: int, loss_mask: torch.Tensor) -> torch.Tensor:
    """GRPO fallback with gamma=lambda=1 and full-update masked whitening."""
    if not torch.isfinite(total_rewards).all():
        raise ValueError('Total rewards must be finite')
    values = total_rewards.float().view(-1, group_size)
    standardized = ((values - values.mean(1, keepdim=True)) /
                    (values.std(1, keepdim=True) + 1e-6)).reshape(-1)
    expanded = standardized[:, None] * loss_mask
    return masked_whiten(expanded, loss_mask)


def finalize_credit(credit: torch.Tensor, loss_mask: torch.Tensor, clip: float | None) -> torch.Tensor:
    """Whiten over the full update batch, apply mask, then optional clipping."""
    result = masked_whiten(credit.float(), loss_mask) * loss_mask
    return result.clamp(-clip, clip) if clip is not None else result
