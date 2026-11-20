"""Sign recognition models.

Input to every model: raw landmarks (B, T, P, 3), NaN where missing.
All normalisation happens INSIDE the model (Preprocess), so it is exported
into the ONNX file and the extension only has to pass raw landmarks.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layout import Layout


class Preprocess(nn.Module):
    """Raw landmarks -> per-frame feature vectors (B, T, F)."""

    def __init__(self, layout: Layout):
        super().__init__()
        self.P = layout.num_points
        self.register_buffer("sh_idx", torch.tensor([layout.left_shoulder, layout.right_shoulder]), persistent=False)
        self.register_buffer("lh_idx", torch.tensor(layout.left_hand.tolist()), persistent=False)
        self.register_buffer("rh_idx", torch.tensor(layout.right_hand.tolist()), persistent=False)
        self.register_buffer("face_idx", torch.tensor(layout.face.tolist()), persistent=False)
        self.out_dim = self.P * 2 * 2 + 2 * 21 * 2 + 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[..., :2]                                   # x, y only (z is noisy)
        nan = torch.isnan(x)
        valid = ~nan[..., 0]                             # (B,T,P)
        x0 = torch.where(nan, torch.zeros_like(x), x)
        vf = valid.to(x0.dtype)

        # ---- body-centred coordinates: centre = mean shoulder point, scale = shoulder width
        sh = x0.index_select(2, self.sh_idx)             # (B,T,2,2)
        shv = vf.index_select(2, self.sh_idx)            # (B,T,2)
        cnt = shv.sum(dim=(1, 2))                        # (B,)
        center_sh = (sh * shv.unsqueeze(-1)).sum(dim=(1, 2)) / cnt.clamp(min=1).unsqueeze(-1)
        allcnt = vf.sum(dim=(1, 2))
        center_all = (x0 * vf.unsqueeze(-1)).sum(dim=(1, 2)) / allcnt.clamp(min=1).unsqueeze(-1)
        center = torch.where((cnt > 0).unsqueeze(-1), center_sh, center_all)          # (B,2)

        both = shv[..., 0] * shv[..., 1]                                               # (B,T)
        d = torch.sqrt(((sh[:, :, 0] - sh[:, :, 1]) ** 2).sum(-1) + 1e-8)               # (B,T)
        scale_sh = (d * both).sum(1) / both.sum(1).clamp(min=1)
        dev = ((x0 - center[:, None, None, :]) ** 2).sum(-1)
        spread = torch.sqrt((dev * vf).sum(dim=(1, 2)) / allcnt.clamp(min=1) + 1e-8)
        scale = torch.where(both.sum(1) > 0, scale_sh, spread).clamp(min=1e-3)       # (B,)

        xn = (x0 - center[:, None, None, :]) / scale[:, None, None, None]
        xn = xn * vf.unsqueeze(-1)

        # ---- velocity
        vel = (xn[:, 1:] - xn[:, :-1]) * (vf[:, 1:] * vf[:, :-1]).unsqueeze(-1)
        vel = F.pad(vel, (0, 0, 0, 0, 1, 0))

        # ---- hand shape: hand points relative to wrist, scaled by wrist->middle-finger-base
        feats = [xn.flatten(2), vel.flatten(2)]
        pres = []
        for idx in (self.lh_idx, self.rh_idx):
            h = x0.index_select(2, idx)                  # (B,T,21,2)
            present = vf.index_select(2, idx)[..., 0]    # (B,T)
            hs = torch.sqrt(((h[:, :, 9] - h[:, :, 0]) ** 2).sum(-1) + 1e-8).clamp(min=1e-3)
            hl = (h - h[:, :, 0:1]) / hs[..., None, None]
            hl = hl * present[..., None, None]
            feats.append(hl.flatten(2))
            pres.append(present)
        pres.append(vf.index_select(2, self.face_idx).amax(-1))
        feats.append(torch.stack(pres, -1))
        return torch.cat(feats, -1)


# ----------------------------------------------------------------------------- blocks
class ConvBlock(nn.Module):
    """Depthwise temporal convolution block (captures local motion)."""

    def __init__(self, d: int, k: int = 17, expand: int = 2, drop: float = 0.1):
        super().__init__()
        e = d * expand
        self.norm = nn.LayerNorm(d)
        self.pre = nn.Linear(d, e)
        self.dw = nn.Conv1d(e, e, k, padding=k // 2, groups=e)
        self.bn = nn.BatchNorm1d(e)
        self.post = nn.Linear(e, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        r = x
        x = F.silu(self.pre(self.norm(x)))
        x = self.bn(self.dw(x.transpose(1, 2))).transpose(1, 2)
        x = self.post(F.silu(x))
        return r + self.drop(x)


class AttnBlock(nn.Module):
    """Plain transformer encoder block written by hand so ONNX export is predictable."""

    def __init__(self, d: int, heads: int = 4, mlp: int = 2, drop: float = 0.1):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.scale = 1.0 / math.sqrt(d // heads)
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * mlp), nn.GELU(), nn.Dropout(drop), nn.Linear(d * mlp, d))
        self.drop = nn.Dropout(drop)
        self.adrop = nn.Dropout(drop)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = self.adrop(torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1))
        o = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(o))
        return x + self.drop(self.ff(self.n2(x)))


# ----------------------------------------------------------------------------- models
class SignConvTransformer(nn.Module):
    def __init__(self, layout: Layout, num_classes: int, dim: int = 192, depth: int = 2,
                 heads: int = 4, kernel: int = 17, drop: float = 0.1, head_drop: float = 0.3):
        super().__init__()
        self.pre = Preprocess(layout)
        self.stem = nn.Sequential(nn.Linear(self.pre.out_dim, dim), nn.LayerNorm(dim))
        self.pos = nn.Parameter(torch.zeros(1, layout.num_frames, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        blocks = []
        for _ in range(depth):
            blocks += [ConvBlock(dim, kernel, drop=drop) for _ in range(3)]
            blocks.append(AttnBlock(dim, heads, drop=drop))
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(head_drop), nn.Linear(dim, num_classes))

    def forward(self, x):
        x = self.stem(self.pre(x)) + self.pos
        x = self.norm(self.blocks(x))
        return self.head(x.mean(1))


class SignGRU(nn.Module):
    """Simple baseline. Train this first to make sure the pipeline works."""

    def __init__(self, layout: Layout, num_classes: int, dim: int = 192, hidden: int = 128,
                 layers: int = 2, drop: float = 0.2, head_drop: float = 0.3):
        super().__init__()
        self.pre = Preprocess(layout)
        self.stem = nn.Sequential(nn.Linear(self.pre.out_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.gru = nn.GRU(dim, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=drop)
        self.head = nn.Sequential(nn.Dropout(head_drop), nn.Linear(2 * hidden, num_classes))

    def forward(self, x):
        x, _ = self.gru(self.stem(self.pre(x)))
        return self.head(x.mean(1))


class SignMLP(nn.Module):
    """Simplest neural model: per-frame MLP, then mean+max pooling over time (no temporal order)."""

    def __init__(self, layout: Layout, num_classes: int, dim: int = 256, drop: float = 0.3, **_):
        super().__init__()
        self.pre = Preprocess(layout)
        self.frame = nn.Sequential(nn.Linear(self.pre.out_dim, dim), nn.LayerNorm(dim), nn.GELU(),
                                   nn.Dropout(drop), nn.Linear(dim, dim), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * dim, dim), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(dim, num_classes))

    def forward(self, x):
        h = self.frame(self.pre(x))
        return self.head(torch.cat([h.mean(1), h.amax(1)], -1))


ARCHS = {"convtx": SignConvTransformer, "gru": SignGRU, "mlp": SignMLP}


def build_model(arch: str, layout: Layout, num_classes: int, **kw) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch}")
    return ARCHS[arch](layout, num_classes, **kw)
