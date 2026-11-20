"""Dataset + augmentation. Works on raw landmark coordinates (units of image height, NaN = missing)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .layout import Layout
from .sequence import resample, trim_to_hands


def read_index(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_by_signer(rows: list[dict], val_signers: list[str] | None, val_frac: float = 0.15, seed: int = 0):
    """Validation = whole signers the model never saw (honest estimate for new users)."""
    signers = sorted({r["signer"] for r in rows})
    rng = np.random.default_rng(seed)
    if val_signers:
        val = set(val_signers)
    elif len(signers) >= 3:
        k = max(1, int(round(len(signers) * val_frac)))
        val = set(rng.choice(signers, size=k, replace=False).tolist())
    else:
        print(f"[warn] only {len(signers)} signer(s): falling back to a random split. "
              "Accuracy will look better than it really is for new people.")
        idx = rng.permutation(len(rows))
        n_val = max(1, int(len(rows) * val_frac))
        val_ids = set(idx[:n_val].tolist())
        return ([r for i, r in enumerate(rows) if i not in val_ids],
                [r for i, r in enumerate(rows) if i in val_ids], [])
    train = [r for r in rows if r["signer"] not in val]
    valr = [r for r in rows if r["signer"] in val]
    return train, valr, sorted(val)


class Augmenter:
    def __init__(self, layout: Layout, rng: np.random.Generator | None = None):
        self.layout = layout
        self.rng = rng or np.random.default_rng()

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        r = self.rng
        seq = seq.copy()
        n = len(seq)
        # --- temporal: random crop + random frame drop (speed changes come from resampling)
        if n >= 8 and r.random() < 0.8:
            keep = int(round(n * r.uniform(0.8, 1.0)))
            start = r.integers(0, n - keep + 1)
            seq = seq[start:start + keep]
        if len(seq) >= 10 and r.random() < 0.5:
            mask = r.random(len(seq)) > r.uniform(0.0, 0.15)
            if mask.sum() >= 6:
                seq = seq[mask]
        # --- mirror (left-handed signer)
        if r.random() < 0.5:
            seq[..., 0] = 1.0 - seq[..., 0]
            seq = seq[:, self.layout.flip_perm]
        # --- affine around image centre
        if r.random() < 0.9:
            ang = np.deg2rad(r.uniform(-15, 15))
            s = r.uniform(0.85, 1.15)
            aspect = r.uniform(0.85, 1.15)
            shift = r.uniform(-0.08, 0.08, size=2)
            xy = seq[..., :2] - 0.5
            xy[..., 0] *= s * aspect
            xy[..., 1] *= s
            c, si = np.cos(ang), np.sin(ang)
            x = xy[..., 0] * c - xy[..., 1] * si
            y = xy[..., 0] * si + xy[..., 1] * c
            seq[..., 0] = x + 0.5 + shift[0]
            seq[..., 1] = y + 0.5 + shift[1]
        # --- jitter
        seq[..., :2] += r.normal(0, 0.003, size=seq[..., :2].shape).astype(np.float32)
        # --- simulate detector failures
        if r.random() < 0.1:
            seq[:, self.layout.face] = np.nan
        if r.random() < 0.2 and len(seq) > 4:
            hand = self.layout.left_hand if r.random() < 0.5 else self.layout.right_hand
            drop = r.random(len(seq)) < 0.15
            seq[np.ix_(drop, hand)] = np.nan
        return seq.astype(np.float32)


class SignDataset:
    """Torch-style dataset (no torch import here so it can be tested with numpy only)."""

    def __init__(self, rows: list[dict], labels: list[str], layout: Layout, root: Path,
                 train: bool = False, cache: bool = True, seed: int = 0, augment: bool = True,
                 drop_face: bool = False):
        self.rows = rows
        self.label2id = {l: i for i, l in enumerate(labels)}
        self.layout = layout
        self.root = Path(root)
        self.train = train
        self.aug = Augmenter(layout, np.random.default_rng(seed)) if (train and augment) else None
        self.drop_face = drop_face  # train/run the model without face landmarks (faster in the browser)
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.rows)

    def load(self, i: int) -> np.ndarray:
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        p = Path(self.rows[i]["path"])
        if not p.is_absolute():
            p = self.root / p
        seq = np.load(p).astype(np.float32)
        seq = trim_to_hands(seq, self.layout, self.layout.segmenter["trim_pad"])
        if self.drop_face:
            seq = seq.copy()
            seq[:, self.layout.face] = np.nan
        if self.cache is not None:
            self.cache[i] = seq
        return seq

    def __getitem__(self, i: int):
        seq = self.load(i)
        if self.aug is not None:
            seq = self.aug(seq)
        x = resample(seq, self.layout.num_frames)
        y = self.label2id[self.rows[i]["label"]]
        return x, y
