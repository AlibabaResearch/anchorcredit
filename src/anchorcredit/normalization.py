"""Masked normalization extracted without changing numerical semantics. See NOTICE."""
import torch

def masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int=None) -> torch.Tensor:
    if dim is not None:
        mask_sum = mask.sum(axis=dim)
        return torch.where(mask_sum > 0, (tensor * mask).sum(axis=dim) / (mask_sum + 1e-08), torch.zeros_like(mask_sum))
    else:
        return (tensor * mask).sum() / (mask.sum() + 1e-08)

def masked_var(values, mask, unbiased=True):
    """Compute variance of tensor with masked values."""
    mean = masked_mean(values, mask)
    centered_values = values - mean
    variance = masked_mean(centered_values ** 2, mask)
    if unbiased:
        mask_sum = mask.sum()
        if mask_sum == 0:
            raise ValueError('At least one element in the mask has to be 1.')
        if mask_sum == 1:
            raise ValueError('The sum of the mask is one, which can cause a division by zero.')
        bessel_correction = mask_sum / (mask_sum - 1)
        variance = variance * bessel_correction
    return variance

def masked_whiten(values: torch.Tensor, mask: torch.Tensor, shift_mean: bool=True):
    """Whiten values with masked values."""
    (mean, var) = (masked_mean(values, mask), masked_var(values, mask))
    whitened = (values - mean) * torch.rsqrt(var + 1e-08)
    if not shift_mean:
        whitened += mean
    return whitened
