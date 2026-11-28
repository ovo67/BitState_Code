"""Standard floating-point GRU language model (PyTorch reset-after GRU)."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class FloatGRUOutput:
    logits: torch.Tensor
    hidden_state: torch.Tensor


def float_gru_parameter_count(vocab_size: int, hidden_dim: int, num_layers: int = 2) -> int:
    """Tied embedding/head, six gate matrices and six bias vectors per layer."""
    if min(vocab_size, hidden_dim, num_layers) < 1:
        raise ValueError("vocab_size, hidden_dim and num_layers must be positive")
    return vocab_size * hidden_dim + num_layers * (6 * hidden_dim**2 + 6 * hidden_dim)


class FloatGRULanguageModel(nn.Module):
    """Embedding -> standard GRU -> tied bias-free vocabulary projection.

    Gates use sigmoid, the candidate uses tanh, and each sequence starts at
    zero unless an explicit hidden_state is supplied. No quantization, STE,
    residual connections, normalization, dropout, or positional embeddings.
    The shared corpus trainer supplies right-padded sequences and excludes
    padding from the loss; attention_mask is accepted for that interface.
    """

    def __init__(self, vocab_size: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        float_gru_parameter_count(vocab_size, hidden_dim, num_layers)
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers, batch_first=True)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, attention_mask=None, use_cache=False,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> FloatGRUOutput:
        if use_cache:
            raise ValueError("use hidden_state explicitly instead of use_cache")
        output, hidden = self.gru(self.embedding(input_ids), hidden_state)
        return FloatGRUOutput(F.linear(output, self.embedding.weight), hidden)
