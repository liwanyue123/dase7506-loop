"""Looped GPT: a k-layer block applied L times.

(k, L) has the same parameters as a k-layer model and the same block
applications as a k*L-layer model with untied weights. Input injection
optionally adds the token and position embeddings again after the first loop.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width {width} must be divisible by heads {heads}")
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class LoopGPT(nn.Module):
    def __init__(self, vocab, width, heads, layers, loops, context, inject=False):
        super().__init__()
        if layers < 1 or loops < 1:
            raise ValueError("layers and loops must be positive")
        self.vocab = vocab
        self.width = width
        self.heads = heads
        self.layers = layers
        self.loops = loops
        self.context = context
        self.inject = inject
        self.token = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.apply(self._init)
        self.head.weight = self.token.weight

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids, position_offsets=None):
        if ids.shape[1] > self.context:
            raise ValueError(f"sequence length {ids.shape[1]} exceeds context {self.context}")
        positions = torch.arange(ids.shape[1], device=ids.device)
        if position_offsets is not None:
            if position_offsets.shape != (ids.shape[0],):
                raise ValueError("position_offsets must contain one offset per example")
            positions = positions + position_offsets[:, None]
        embedding = self.token(ids) + self.pos(positions)
        hidden = embedding
        for step in range(self.loops):
            if self.inject and step > 0:
                hidden = hidden + embedding
            for block in self.blocks:
                hidden = block(hidden)
        return self.head(self.norm(hidden))

    def param_report(self):
        total = sum(p.numel() for p in self.parameters())
        blocks = sum(p.numel() for p in self.blocks.parameters()) + self.norm.weight.numel() + self.norm.bias.numel()
        return {
            "parameters": total,
            "block_parameters": blocks,
            "layers": self.layers,
            "loops": self.loops,
            "block_applications": self.layers * self.loops,
            "width": self.width,
            "heads": self.heads,
            "context": self.context,
            "inject": self.inject,
            "vocab": self.vocab,
        }
