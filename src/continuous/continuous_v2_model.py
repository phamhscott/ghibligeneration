"""Continuous task v2 — Step 2: 1D-UNet flow-matching model for EnCodec latents.

Input/output: (B, 128, 450) float tensors in *normalized* latent space
(after subtracting per-channel mean and dividing by per-channel std from
the training set).

Architecture
------------
A 1D UNet with three levels and FiLM-conditioned residual blocks.  Time
conditioning is sinusoidal → MLP → FiLM (per-channel scale + shift)
injected at every residual block.  At the bottleneck the sequence is
~112 frames, short enough that multi-head self-attention is cheap and
helps long-range coherence (sustained notes, phrase structure).

We also expose ``FlowModelWrapper`` mirroring v1's convention so the
sampler can use the standard diffusion direction (t=1 noise → t=0 data).
"""

import math
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Time embedding ───────────────────────────────────────────────────────────

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):  # (B,)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000) * torch.arange(half, device=t.device) / max(half - 1, 1)
        )
        ang = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


# ── Self-attention block (used at bottleneck) ────────────────────────────────

class SelfAttention1D(nn.Module):
    """Multi-head self-attention over the time axis of a (B, C, T) tensor."""
    def __init__(self, channels, n_heads=8, groups=8):
        super().__init__()
        assert channels % n_heads == 0
        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)
        self.n_heads = n_heads
        self.head_dim = channels // n_heads

    def forward(self, x):              # (B, C, T)
        B, C, T = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)              # (B, 3C, T)
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(B, self.n_heads, self.head_dim, T).transpose(-1, -2)
        k = k.reshape(B, self.n_heads, self.head_dim, T).transpose(-1, -2)
        v = v.reshape(B, self.n_heads, self.head_dim, T).transpose(-1, -2)
        a = F.scaled_dot_product_attention(q, k, v)   # (B, H, T, D)
        a = a.transpose(-1, -2).reshape(B, C, T)
        return x + self.proj(a)


# ── ResBlock with FiLM ───────────────────────────────────────────────────────

class FiLMResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(t_dim, out_ch * 2)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + scale[:, :, None]) + shift[:, :, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


# ── UNet1D ───────────────────────────────────────────────────────────────────

class UNet1DFlowNet(nn.Module):
    """Three-level encoder-decoder UNet for (128, T) latents."""

    def __init__(self, in_ch=128, base=192, t_dim=192,
                 blocks_per_level=2, mults=(1, 2, 3), mid_attn=False,
                 attn_heads=8):
        super().__init__()
        self.in_ch = in_ch
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(t_dim),
            nn.Linear(t_dim, t_dim * 2),
            nn.SiLU(),
            nn.Linear(t_dim * 2, t_dim),
        )
        chs = [base * m for m in mults]                # e.g. [192, 384, 576]

        # Input projection
        self.in_conv = nn.Conv1d(in_ch, chs[0], 3, padding=1)

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev = chs[0]
        for i, c in enumerate(chs):
            for _ in range(blocks_per_level):
                self.enc_blocks.append(FiLMResBlock1D(prev, c, t_dim))
                prev = c
            if i < len(chs) - 1:
                self.downs.append(nn.Conv1d(c, c, 4, stride=2, padding=1))

        # Mid
        self.mid1 = FiLMResBlock1D(chs[-1], chs[-1], t_dim)
        self.mid_attn = (
            SelfAttention1D(chs[-1], n_heads=attn_heads) if mid_attn else nn.Identity()
        )
        self.mid2 = FiLMResBlock1D(chs[-1], chs[-1], t_dim)

        # Decoder (skips from encoder ends per level)
        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        prev = chs[-1]
        for i, c in enumerate(reversed(chs)):
            if i > 0:
                self.ups.append(nn.ConvTranspose1d(prev, c, 4, stride=2, padding=1))
                prev = c
            for j in range(blocks_per_level):
                in_c = prev + c if j == 0 else c
                self.dec_blocks.append(FiLMResBlock1D(in_c, c, t_dim))
                prev = c

        # Output projection
        self.out_norm = nn.GroupNorm(min(8, chs[0]), chs[0])
        self.out_conv = nn.Conv1d(chs[0], in_ch, 3, padding=1)

        self.blocks_per_level = blocks_per_level
        self.n_levels = len(chs)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = self.in_conv(x)

        # Encoder pass — collect per-level final activation as skip
        skips = []
        idx = 0
        for lvl in range(self.n_levels):
            for _ in range(self.blocks_per_level):
                h = self.enc_blocks[idx](h, t_emb)
                idx += 1
            skips.append(h)
            if lvl < self.n_levels - 1:
                h = self.downs[lvl](h)

        # Mid
        h = self.mid1(h, t_emb)
        if not isinstance(self.mid_attn, nn.Identity):
            h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        # Decoder — pop skips in reverse
        idx = 0
        for lvl in range(self.n_levels):
            if lvl > 0:
                h = self.ups[lvl - 1](h)
            skip = skips[-(lvl + 1)]
            # Match shape if upsampling produces +/-1 frame
            if h.shape[-1] != skip.shape[-1]:
                h = F.pad(h, (0, skip.shape[-1] - h.shape[-1]))
            for j in range(self.blocks_per_level):
                if j == 0:
                    h = torch.cat([h, skip], dim=1)
                h = self.dec_blocks[idx](h, t_emb)
                idx += 1

        h = self.out_conv(F.silu(self.out_norm(h)))
        return h


# ── Convention wrapper (mirrors v1) ──────────────────────────────────────────

class FlowModelWrapper(nn.Module):
    """Flips natural (t=0 noise → t=1 data) to diffusion (t=1 noise → t=0 data)."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x, t):
        return -self.inner(x, 1.0 - t)


# ── Save / load ──────────────────────────────────────────────────────────────

def count_params(model):
    return sum(p.numel() for p in model.parameters())


def save_flow_model(model, path: Path, config: dict, **extras):
    payload = {"state_dict": model.state_dict(), "config": config}
    payload.update(extras)
    torch.save(payload, path)


def load_flow_model(path: Path, device="cpu", wrap=True) -> Tuple[nn.Module, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = payload["config"]
    inner = UNet1DFlowNet(
        in_ch=cfg["in_ch"],
        base=cfg["base"],
        t_dim=cfg["t_dim"],
        blocks_per_level=cfg["blocks_per_level"],
        mults=tuple(cfg["mults"]),
        mid_attn=cfg.get("mid_attn", False),
        attn_heads=cfg.get("attn_heads", 8),
    )
    inner.load_state_dict(payload["state_dict"])
    inner.to(device).eval()
    model = FlowModelWrapper(inner) if wrap else inner
    return model, payload


if __name__ == "__main__":
    # Smoke test — default
    m = UNet1DFlowNet()
    x = torch.randn(2, 128, 450)
    t = torch.rand(2)
    y = m(x, t)
    print(f"default          params={count_params(m)/1e6:.2f}M  out={tuple(y.shape)}")
    assert y.shape == x.shape

    # Smoke test — big config (with self-attention at bottleneck)
    m2 = UNet1DFlowNet(base=256, t_dim=256, blocks_per_level=3,
                      mults=(1, 2, 3), mid_attn=True)
    y2 = m2(x, t)
    print(f"big + mid_attn   params={count_params(m2)/1e6:.2f}M  out={tuple(y2.shape)}")
    assert y2.shape == x.shape
