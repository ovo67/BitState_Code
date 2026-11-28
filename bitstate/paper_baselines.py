"""Matched-budget reference LMs for the prepared TinyStories/WikiText streams."""

from dataclasses import dataclass
import math
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .bitnet import BitLinear, RMSNorm
from .scan import _parallel_affine_scan


@dataclass(frozen=True)
class BaselineConfig:
    vocab_size: int
    hidden_dim: int
    num_layers: int
    max_seq_len: int = 128
    intermediate_dim: int = 0
    num_heads: int = 1
    state_dim: int = 128
    head_dim: int = 16
    decoder_dims: tuple[int, int] = (0, 0)


class MatMulFreeBlock(nn.Module):
    """MLGRU and SwiGLU as implemented in the authors' HGRNBit model."""

    def __init__(self, config: BaselineConfig):
        super().__init__()
        dim, inner = config.hidden_dim, config.intermediate_dim
        self.mixer_norm = RMSNorm(dim)
        self.input_proj = BitLinear(dim, dim, "1.58")
        self.forget_proj = BitLinear(dim, dim, "1.58")
        self.gate_proj = BitLinear(dim, dim, "1.58")
        self.gate_norm = RMSNorm(dim, eps=1e-5)
        self.output_proj = BitLinear(dim, dim, "1.58")
        self.channel_norm = RMSNorm(dim)
        self.channel_gate = BitLinear(dim, 2 * inner, "1.58")
        self.channel_down = BitLinear(inner, dim, "1.58")
        with torch.no_grad():
            for projection in (self.input_proj, self.forget_proj,
                               self.gate_proj, self.output_proj):
                nn.init.xavier_uniform_(projection.weight, gain=2 ** -2.5)
            for projection in (self.output_proj, self.channel_down):
                projection.weight.div_(math.sqrt(2 * config.num_layers))

    def forward(self, x: Tensor, lower_bound: Tensor) -> Tensor:
        h = self.mixer_norm(x)
        forget = self.forget_proj(h).float().sigmoid()
        forget = lower_bound + (1 - lower_bound) * forget
        write = (1 - forget) * F.silu(self.input_proj(h).float())
        state = _parallel_affine_scan(forget, write, torch.zeros_like(write[:, 0]))
        x = x + self.output_proj(self.gate_norm(self.gate_proj(h)) * F.silu(state))
        gate, value = self.channel_gate(self.channel_norm(x)).chunk(2, dim=-1)
        return x + self.channel_down(F.silu(gate) * value)


class MatMulFreeLM(nn.Module):
    def __init__(self, config: BaselineConfig):
        super().__init__()
        dim = config.hidden_dim
        self.embedding = nn.Embedding(config.vocab_size, dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(MatMulFreeBlock(config) for _ in range(config.num_layers))
        self.lower_bound = nn.Parameter(torch.zeros(config.num_layers, dim))
        self.norm = RMSNorm(dim)
        self.head = BitLinear(dim, config.vocab_size, "1.58")

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        # Corpus windows are right padded. Earlier outputs are independent of padding.
        x = self.embedding(input_ids)
        bounds = self.lower_bound.softmax(dim=0)
        for block, lower in zip(self.blocks, bounds.cumsum(dim=0) - bounds[0]):
            x = block(x, lower)
        return SimpleNamespace(logits=self.head(self.norm(x)))

    def storage_bits(self):
        projections = [layer for layer in self.modules() if isinstance(layer, BitLinear)]
        ternary = sum(layer.weight.numel() for layer in projections)
        total = sum(p.numel() for p in self.parameters())
        return 2 * ternary + 16 * (total - ternary + len(projections))


def binary_ste(value: Tensor) -> Tensor:
    """Mean-threshold 0/1 weights or biases with identity backward."""
    with torch.no_grad():
        hard = (value > value.mean()).to(value.dtype)
    return hard + (value - value.detach())


def normalize(x: Tensor) -> Tensor:
    return F.layer_norm(x.float(), (x.size(-1),), eps=1e-5)


class BinaryNormalizedLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        return normalize(F.linear(x, binary_ste(self.weight), binary_ste(self.bias)))


class BinaryNormalizedEmbedding(BinaryNormalizedLinear):
    def forward(self, indices: Tensor) -> Tensor:
        # Gathering columns computes the one-hot projection in Algorithm 4.
        weight = binary_ste(self.weight).transpose(0, 1)
        return normalize(F.embedding(indices, weight) + binary_ste(self.bias))


class BinaryNormalizedBlock(nn.Module):
    def __init__(self, config: BaselineConfig):
        super().__init__()
        dim = config.hidden_dim
        self.num_heads = config.num_heads
        self.head_dim = dim // self.num_heads
        self.query = BinaryNormalizedLinear(dim, dim)
        self.key = BinaryNormalizedLinear(dim, dim)
        self.value = BinaryNormalizedLinear(dim, dim)
        self.attention_output = BinaryNormalizedLinear(dim, dim)
        self.ffn_up = BinaryNormalizedLinear(dim, 2 * dim)
        self.ffn_down = BinaryNormalizedLinear(2 * dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        def heads(proj):
            return proj(x).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

        attention = F.scaled_dot_product_attention(
            heads(self.query), heads(self.key), heads(self.value), is_causal=True,
        )
        x = normalize(x + self.attention_output(attention.transpose(1, 2).flatten(-2)))
        return normalize(x + self.ffn_down(F.gelu(self.ffn_up(x))))


class BinaryNormalizedLM(nn.Module):
    """Cabral et al. Algorithms 1, 4–6 and 8 with a strict causal mask."""

    def __init__(self, config: BaselineConfig):
        super().__init__()
        dim = config.hidden_dim
        first, second = config.decoder_dims
        self.token_embedding = BinaryNormalizedEmbedding(config.vocab_size, dim)
        self.position_embedding = BinaryNormalizedEmbedding(config.max_seq_len, dim)
        self.blocks = nn.Sequential(*(BinaryNormalizedBlock(config) for _ in range(config.num_layers)))
        self.decoder_up = BinaryNormalizedLinear(dim, first)
        self.decoder_down = BinaryNormalizedLinear(first, second)
        self.head = BinaryNormalizedLinear(second, config.vocab_size)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        x = normalize(self.token_embedding(input_ids) + self.position_embedding(positions))
        x = self.blocks(x)
        x = F.gelu(self.decoder_up(x))
        x = F.gelu(self.decoder_down(x))
        return SimpleNamespace(logits=self.head(x))

    def storage_bits(self):
        return sum(p.numel() for p in self.parameters())


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    rotary, rest = x.split((2 * cos.size(-1), x.size(-1) - 2 * cos.size(-1)), dim=-1)
    re, im = rotary.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.cat((torch.stack((cos * re - sin * im, sin * re + cos * im), dim=-1)
                      .flatten(-2), rest), dim=-1)


def mamba3_siso(q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor,
                dt: Tensor, trap: Tensor) -> Tensor:
    """Batched window form of the Mamba-3 exponential-trapezoidal recurrence.

    Heads precede time. The current write has gamma_t = dt_t * trap_t.
    Past writes include the previous-token contribution from the next step,
    whose beta contains that step's decay already included in `decay`.
    """
    prefix = log_decay.cumsum(dim=-1)
    positions = torch.arange(v.size(-2), device=v.device)
    past = positions[:, None] > positions[None, :]
    decay = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill(~past, -torch.inf).exp()
    gamma = dt * trap
    next_beta_without_decay = F.pad((dt * (1 - trap))[..., 1:], (0, 1))
    scores = q @ k.transpose(-1, -2)
    history = (scores.float() * decay * (gamma + next_beta_without_decay).unsqueeze(-2)) @ v
    current = (q * k).sum(dim=-1) * gamma
    return history + current.unsqueeze(-1) * v


class Mamba3Block(nn.Module):
    """SISO mixer with one B/C group, partial rotary state and gated MLP."""

    def __init__(self, config: BaselineConfig):
        super().__init__()
        dim, state = config.hidden_dim, config.state_dim
        self.head_dim = config.head_dim
        self.num_heads = 2 * dim // self.head_dim
        self.splits = (2 * dim, 2 * dim, state, state, self.num_heads,
                       self.num_heads, self.num_heads, state // 4)
        self.norm = RMSNorm(dim, eps=1e-5)
        self.in_proj = nn.Linear(dim, sum(self.splits), bias=False)
        self.k_norm = RMSNorm(state, eps=1e-5)
        self.q_norm = RMSNorm(state, eps=1e-5)
        self.k_bias = nn.Parameter(torch.ones(self.num_heads, 1, state))
        self.q_bias = nn.Parameter(torch.ones(self.num_heads, 1, state))
        dt = torch.empty(self.num_heads).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.skip = nn.Parameter(torch.ones(self.num_heads, 1, 1))
        self.out_proj = nn.Linear(2 * dim, dim, bias=False)
        self.mlp_norm = RMSNorm(dim, eps=1e-5)
        self.mlp_up = nn.Linear(dim, 2 * config.intermediate_dim, bias=False)
        self.mlp_down = nn.Linear(config.intermediate_dim, dim, bias=False)
        with torch.no_grad():
            for projection in (self.out_proj, self.mlp_down):
                projection.weight.div_(math.sqrt(2 * config.num_layers))

    def forward(self, x: Tensor) -> Tensor:
        z, v, k, q, dt, a, trap, angles = self.in_proj(self.norm(x)).split(self.splits, dim=-1)
        v = v.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2).float()
        z = z.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2).float()
        dt = F.softplus(dt.float() + self.dt_bias).transpose(1, 2)
        a = a.float()
        decay_rate = a.clamp_min(0) + (1 - a.clamp_max(0)).reciprocal()
        log_decay = -decay_rate.clamp_min(1e-4).transpose(1, 2) * dt
        angles = (math.pi * angles.float().tanh().unsqueeze(1) * dt.unsqueeze(-1)).cumsum(dim=2)
        cos, sin = angles.cos(), angles.sin()
        k = rotate(self.k_norm(k.float()).unsqueeze(1) + self.k_bias, cos, sin)
        q = rotate(self.q_norm(q.float()).unsqueeze(1) + self.q_bias, cos, sin)
        y = mamba3_siso(q, k, v, log_decay, dt, trap.float().sigmoid().transpose(1, 2))
        y = ((y + self.skip * v) * F.silu(z)).transpose(1, 2).flatten(-2)
        x = x + self.out_proj(y)
        value, gate = self.mlp_up(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.mlp_down(value * F.silu(gate))


class Mamba3LM(nn.Module):
    def __init__(self, config: BaselineConfig):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.Sequential(*(Mamba3Block(config) for _ in range(config.num_layers)))
        self.norm = RMSNorm(config.hidden_dim, eps=1e-5)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.norm(self.blocks(self.embedding(input_ids)))
        return SimpleNamespace(logits=F.linear(x, self.embedding.weight))

    def storage_bits(self):
        return 32 * sum(p.numel() for p in self.parameters())


BASELINE_MODELS = {
    "matmul_free": MatMulFreeLM,
    "mamba3": Mamba3LM,
    "binary_normalized": BinaryNormalizedLM,
}
