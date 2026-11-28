"""Associative scan for affine recurrent updates."""

import torch
from torch import Tensor

def _parallel_affine_scan(
    multiplier: Tensor,
    additive: Tensor,
    initial: Tensor,
) -> Tensor:
    """Inclusive associative scan for ``h[t] = a[t] h[t-1] + b[t]``."""
    if multiplier.shape != additive.shape or multiplier.ndim != 3:
        raise ValueError("affine scan expects matching [B,T,D] tensors")
    if initial.shape != multiplier.shape[::2]:
        raise ValueError("initial state must have shape [B,D]")

    prefix_a = multiplier
    prefix_b = additive
    offset = 1
    sequence_length = multiplier.shape[1]
    while offset < sequence_length:
        old_a = prefix_a
        old_b = prefix_b
        right_a = old_a[:, offset:]
        prefix_a = torch.cat((
            old_a[:, :offset],
            right_a * old_a[:, :-offset],
        ), dim=1)
        prefix_b = torch.cat((
            old_b[:, :offset],
            old_b[:, offset:] + right_a * old_b[:, :-offset],
        ), dim=1)
        offset *= 2
    return prefix_a * initial.unsqueeze(1) + prefix_b
