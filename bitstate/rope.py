"""Floating causal Transformer with vanilla RoPE and tied embeddings."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from .bitnet import RMSNorm, apply_rope


@dataclass(frozen=True)
class FloatRoPEConfig:
    vocab_size: int
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    intermediate_dim: int = 320
    max_seq_len: int = 128

    def __post_init__(self):
        if min(self.vocab_size, self.hidden_dim, self.num_layers, self.num_heads,
               self.intermediate_dim, self.max_seq_len) < 1:
            raise ValueError('all dimensions must be positive')
        if self.hidden_dim % self.num_heads or (self.hidden_dim // self.num_heads) % 2:
            raise ValueError('RoPE requires an even integer head dimension')

class FloatRoPEBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, f = cfg.hidden_dim, cfg.intermediate_dim
        self.num_heads = cfg.num_heads
        self.head_dim = h // cfg.num_heads
        self.attn_norm = RMSNorm(h)
        self.ffn_norm = RMSNorm(h)
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            setattr(self, name, nn.Linear(h, h, bias=False))
        self.gate_proj = nn.Linear(h, f, bias=False)
        self.up_proj = nn.Linear(h, f, bias=False)
        self.down_proj = nn.Linear(f, h, bias=False)

    def forward(self, x):
        b, t, h = x.shape
        normed = self.attn_norm(x)
        def heads(projection):
            return projection(normed).reshape(b,t,self.num_heads,self.head_dim).transpose(1,2)
        q, k = apply_rope(heads(self.q_proj)), apply_rope(heads(self.k_proj))
        attn = F.scaled_dot_product_attention(q, k, heads(self.v_proj), is_causal=True)
        x = x + self.o_proj(attn.transpose(1,2).contiguous().reshape(b,t,h))
        normed = self.ffn_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(normed)) * self.up_proj(normed))


class FloatRoPELM(nn.Module):
    """Pre-RMSNorm, bias-free attention/SwiGLU, tied embedding/output head.

    Position encodings use the exact base-10000 RoPE function used by BitNet.
    Masks may contain trailing padding only; causal attention isolates it.
    """
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.layers = nn.ModuleList(FloatRoPEBlock(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_dim)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        if use_cache:
            raise ValueError('KV caching is not implemented')
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.max_seq_len:
            raise ValueError('input must be [B,T] within max_seq_len')
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(logits=F.linear(self.norm(x), self.embedding.weight))
