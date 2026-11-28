"""Small BitNet causal LM for matched low-bit language-model baselines.

The trainable weights are float shadows. BitLinear uses an STE for binary or
absmean ternary weights and per-token symmetric 8-bit activations. This module
uses ordinary PyTorch matmuls, so it is a training/reference implementation,
not a packed integer inference kernel.
"""

from dataclasses import dataclass
import math
from types import SimpleNamespace

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BitNetConfig:
    vocab_size: int
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    intermediate_dim: int = 512
    max_seq_len: int = 128
    weight_bits: str = "1.58"
    float_storage_bits: int = 32
    implementation: str = "bitnet_b1_58"
    ternary_storage_bits: float = math.log2(3)

    def __post_init__(self):
        if self.weight_bits not in {"1", "1.58"}:
            raise ValueError("weight_bits must be '1' or '1.58'")
        if self.float_storage_bits not in {16, 32}:
            raise ValueError("float_storage_bits must be 16 or 32")
        if self.ternary_storage_bits not in {1.58, math.log2(3), 2.0}:
            raise ValueError("ternary_storage_bits must be 1.58, log2(3), or 2")
        if self.implementation not in {"bitnet_b1_58", "legacy"}:
            raise ValueError("implementation must be 'bitnet_b1_58' or 'legacy'")
        if self.vocab_size < 2 or self.hidden_dim < 2:
            raise ValueError("vocab_size and hidden_dim must be at least 2")
        if self.num_layers < 1 or self.num_heads < 1 or self.intermediate_dim < 1:
            raise ValueError("layers, heads, and intermediate_dim must be positive")
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if (self.hidden_dim // self.num_heads) % 2:
            raise ValueError("head dimension must be even for RoPE")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2")


def quantize_weight(weight: Tensor, bits: str, *, implementation: str = "bitnet_b1_58") -> Tensor:
    """Quantize each matrix, including its absmean dequantization scale."""
    if implementation not in {"bitnet_b1_58", "legacy"}:
        raise ValueError("unknown BitNet implementation")
    if bits == "1":
        centered = weight - weight.mean()
        if implementation == "bitnet_b1_58":
            hard = centered.sign() * weight.abs().mean()
        else:
            hard = torch.where(centered > 0, 1.0, -1.0)
    elif bits == "1.58":
        scale = weight.abs().mean().clamp_min(1e-5)
        hard = (weight / scale).round().clamp(-1, 1)
        if implementation == "bitnet_b1_58":
            hard = hard * scale
    else:
        raise ValueError("weight_bits must be '1' or '1.58'")
    return weight + (hard - weight).detach()


def quantize_activation(x: Tensor, *, implementation: str = "bitnet_b1_58") -> Tensor:
    """Symmetric absmax INT8 quantization over each token's hidden vector."""
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127
    lower = -127 if implementation == "legacy" else -128
    hard = (x / scale).round().clamp(lower, 127) * scale
    return x + (hard - x).detach()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps).to(x.dtype) * self.weight


class BitLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, weight_bits: str,
                 implementation: str = "bitnet_b1_58"):
        super().__init__()
        self.norm = (nn.LayerNorm(in_features) if implementation == "legacy"
                     else RMSNorm(in_features))
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_bits = weight_bits
        self.implementation = implementation
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        weight = quantize_weight(self.weight, self.weight_bits,
                                 implementation=self.implementation)
        if self.implementation == "legacy" and self.weight_bits == "1":
            # Preserve the exact pre-correction binary forward pass.
            weight = weight * self.weight.abs().mean()
        return F.linear(quantize_activation(self.norm(x),
                                            implementation=self.implementation), weight)


def apply_rope(x: Tensor) -> Tensor:
    # x: batch, heads, sequence, head_dim
    length, dim = x.shape[-2:]
    positions = torch.arange(length, device=x.device, dtype=torch.float32)
    frequencies = 1.0 / (10000 ** (
        torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim
    ))
    angles = torch.outer(positions, frequencies)
    cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin,
                        even * sin + odd * cos), dim=-1).flatten(-2)


class BitNetBlock(nn.Module):
    def __init__(self, config: BitNetConfig):
        super().__init__()
        h = config.hidden_dim
        self.num_heads = config.num_heads
        self.head_dim = h // config.num_heads
        outer_norm = RMSNorm if config.implementation == "legacy" else nn.Identity
        self.attn_norm = outer_norm(h) if config.implementation == "legacy" else outer_norm()
        self.q_proj = BitLinear(h, h, config.weight_bits, config.implementation)
        self.k_proj = BitLinear(h, h, config.weight_bits, config.implementation)
        self.v_proj = BitLinear(h, h, config.weight_bits, config.implementation)
        self.o_proj = BitLinear(h, h, config.weight_bits, config.implementation)
        self.ffn_norm = outer_norm(h) if config.implementation == "legacy" else outer_norm()
        self.gate_proj = BitLinear(h, config.intermediate_dim, config.weight_bits,
                                   config.implementation)
        self.up_proj = BitLinear(h, config.intermediate_dim, config.weight_bits,
                                 config.implementation)
        self.down_proj = BitLinear(config.intermediate_dim, h, config.weight_bits,
                                   config.implementation)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        h = self.attn_norm(x)

        def heads(projection):
            return projection(h).view(batch, length, self.num_heads,
                                      self.head_dim).transpose(1, 2)

        q, k, v = apply_rope(heads(self.q_proj)), apply_rope(heads(self.k_proj)), heads(self.v_proj)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attention = attention.transpose(1, 2).contiguous().view(batch, length, -1)
        x = x + self.o_proj(attention)
        h = self.ffn_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class BitNetLM(nn.Module):
    """LLaMA-style RoPE/SwiGLU/RMSNorm LM with BitLinear projections."""
    def __init__(self, config: BitNetConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.layers = nn.ModuleList(BitNetBlock(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        # The paper leaves embeddings and final prediction layer in full precision.
        nn.init.normal_(self.embed_tokens.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(self, input_ids: Tensor, attention_mask=None, use_cache=False):
        if use_cache:
            raise ValueError("BitNetLM does not implement KV caching")
        if input_ids.ndim != 2 or input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("input must be [batch, sequence <= max_seq_len]")
        # Prepared-stream batches pad only at the right. Causal attention means
        # those trailing tokens cannot affect logits at valid positions.
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.norm(x)))

    def parameter_bits(self) -> dict:
        bitlinears = [module for module in self.modules()
                      if isinstance(module, BitLinear)]
        matrix = sum(module.weight.numel() for module in bitlinears)
        other = sum(parameter.numel() for parameter in self.parameters()) - matrix
        bits = 1 if self.config.weight_bits == "1" else self.config.ternary_storage_bits
        binary_scales = len(bitlinears) if self.config.weight_bits == "1" else 0
        ternary_scales = (len(bitlinears) if self.config.weight_bits == "1.58"
                          and self.config.implementation == "bitnet_b1_58" else 0)
        return {"quantized_weights": matrix, "full_precision_parameters": other,
                "quantized_weight_storage_bits": bits,
                "float_storage_bits": self.config.float_storage_bits,
                "binary_scales": binary_scales,
                "ternary_scales": ternary_scales,
                "theoretical_parameter_bits": (
                    matrix * bits + other * self.config.float_storage_bits
                    + (binary_scales + ternary_scales) * self.config.float_storage_bits
                )}
