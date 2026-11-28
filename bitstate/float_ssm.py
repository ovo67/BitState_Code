"""FP32 gated matrix state-space language model with an associative scan.

Each head carries a K x D matrix. Its stable continuous recurrence is
M[t] = f[t] * M[t-1] + (1-f[t]) * outer(k[t], v[t]).
This is a floating matrix SSM / gated linear-attention baseline, not Mamba.
"""
from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def float_ssm_parameter_count(vocab_size: int, hidden_dim: int,
                              num_layers: int = 2, num_heads: int = 4,
                              key_dim: int = 16) -> int:
    if min(vocab_size, hidden_dim, num_layers, num_heads, key_dim) < 1:
        raise ValueError("SSM dimensions must be positive")
    if hidden_dim % num_heads:
        raise ValueError("hidden_dim must be divisible by num_heads")
    # Tied embedding/head, final LayerNorm, and per block:
    # pre-LayerNorm, q/k/v/f input projection and output projection (with biases).
    extra = 2 * num_heads * key_dim + num_heads
    return ((vocab_size + 2) * hidden_dim + num_layers * (
        2 * hidden_dim**2 + (extra + 4) * hidden_dim + extra
    ))


def matrix_scan(keep: Tensor, additive: Tensor,
                initial: Optional[Tensor] = None) -> Tensor:
    """Inclusive affine prefix scan; independent heads, O(log T) stages.

    keep: [B,T,H], additive: [B,T,H,K,D], initial: [B,H,K,D].
    No division by cumulative products, so small forget factors are safe.
    """
    if (keep.ndim != 3 or additive.ndim != 5 or keep.shape[1] < 1
            or keep.shape != additive.shape[:3]):
        raise ValueError("expected [B,T,H] and [B,T,H,K,D] with nonempty time")
    if keep.dtype != additive.dtype or not keep.is_floating_point():
        raise ValueError("scan inputs must share a floating dtype")
    if initial is not None and (initial.shape != additive[:, 0].shape
                                or initial.dtype != additive.dtype):
        raise ValueError("initial state must match [B,H,K,D] and dtype")
    multiplier, accumulated = keep, additive
    offset = 1
    while offset < keep.shape[1]:
        old_multiplier, old_accumulated = multiplier, accumulated
        right = old_multiplier[:, offset:]
        accumulated = torch.cat((
            old_accumulated[:, :offset],
            old_accumulated[:, offset:]
            + right[..., None, None] * old_accumulated[:, :-offset],
        ), dim=1)
        multiplier = torch.cat((old_multiplier[:, :offset],
                                right * old_multiplier[:, :-offset]), dim=1)
        offset *= 2
    if initial is not None:
        accumulated = accumulated + multiplier[..., None, None] * initial[:, None]
    return accumulated


class FloatSSMBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, key_dim: int):
        super().__init__()
        self.num_heads, self.key_dim = num_heads, key_dim
        self.value_dim = hidden_dim // num_heads
        self.norm = nn.LayerNorm(hidden_dim)
        self.input_proj = nn.Linear(hidden_dim, 2 * num_heads * key_dim
                                    + hidden_dim + num_heads)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        with torch.no_grad():
            self.input_proj.bias.zero_()
            # Start with an approximately twenty-token memory time scale.
            self.input_proj.bias[-num_heads:].fill_(math.log(0.95 / 0.05))
            self.output_proj.bias.zero_()

    def forward(self, x: Tensor, valid: Tensor, initial: Optional[Tensor]):
        b, t, d = x.shape
        hk = self.num_heads * self.key_dim
        q, k, v, gate = self.input_proj(self.norm(x)).split(
            (hk, hk, d, self.num_heads), dim=-1,
        )
        q = F.normalize(q.reshape(b, t, self.num_heads, self.key_dim), dim=-1)
        k = F.normalize(k.reshape(b, t, self.num_heads, self.key_dim), dim=-1)
        v = F.silu(v.reshape(b, t, self.num_heads, self.value_dim))
        keep = gate.sigmoid()
        additive = (1 - keep)[..., None, None] * k[..., None] * v[..., None, :]
        # Invalid tokens do not modify recurrent state (also supports interior masks).
        keep = torch.where(valid[..., None], keep, torch.ones_like(keep))
        additive = additive * valid[..., None, None, None]
        states = matrix_scan(keep, additive, initial)
        read = (q.unsqueeze(-2) @ states).squeeze(-2) * math.sqrt(self.key_dim)
        output = x + self.output_proj(read.reshape(b, t, d))
        return output * valid[..., None], states[:, -1]


@dataclass
class FloatSSMOutput:
    logits: Tensor
    matrix_states: Tuple[Tensor, ...]


class FloatSSMLanguageModel(nn.Module):
    """Two residual pre-normalized matrix SSM blocks and a tied vocabulary head.

    Zero state per window unless explicit matrix_states are supplied. No
    quantization, STE, attention softmax, positional embedding, or dropout.
    """
    def __init__(self, vocab_size: int, hidden_dim: int, num_layers: int = 2,
                 num_heads: int = 4, key_dim: int = 16, max_seq_len: int = 128):
        super().__init__()
        float_ssm_parameter_count(vocab_size, hidden_dim, num_layers, num_heads, key_dim)
        if vocab_size < 2 or max_seq_len < 1:
            raise ValueError("vocabulary or sequence length is too small")
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.layers = nn.ModuleList(FloatSSMBlock(hidden_dim, num_heads, key_dim)
                                    for _ in range(num_layers))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, input_ids: Tensor, attention_mask=None, use_cache=False,
                matrix_states: Optional[Tuple[Tensor, ...]] = None) -> FloatSSMOutput:
        if use_cache:
            raise ValueError("use explicit matrix_states instead of use_cache")
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.max_seq_len:
            raise ValueError("input_ids must be [B,T] within max_seq_len")
        valid = (torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None
                 else attention_mask.to(device=input_ids.device, dtype=torch.bool))
        if valid.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids")
        if matrix_states is not None and len(matrix_states) != len(self.layers):
            raise ValueError("provide one matrix state per layer")
        x = self.embedding(input_ids) * valid[..., None]
        final = []
        for index, layer in enumerate(self.layers):
            x, state = layer(x, valid, None if matrix_states is None else matrix_states[index])
            final.append(state)
        logits = F.linear(self.norm(x), self.embedding.weight) * valid[..., None]
        return FloatSSMOutput(logits, tuple(final))
