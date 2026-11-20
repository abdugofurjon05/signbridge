"""Sequence utilities shared by training and the live demo.

These MUST behave exactly like extension/src/shared/segmenter.js:
`trim_to_hands`, `resample` and `Segmenter`.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .layout import Layout


def trim_to_hands(seq: np.ndarray, layout: Layout, pad: int = 2) -> np.ndarray:
    """Cut leading/trailing frames that have no hands (keeps `pad` frames around)."""
    if len(seq) == 0:
        return seq
    present = layout.hand_present(seq)
    if not present.any():
        return seq
    idx = np.flatnonzero(present)
    s = max(0, idx[0] - pad)
    e = min(len(seq), idx[-1] + pad + 1)
    return seq[s:e]


def resample(seq: np.ndarray, T: int) -> np.ndarray:
    """Resample (n,P,3) -> (T,P,3) with linear interpolation.

    If either neighbour is NaN, the nearest frame's value is used instead.
    """
    n = len(seq)
    if n == 0:
        return np.full((T,) + seq.shape[1:], np.nan, np.float32)
    if n == 1:
        return np.repeat(seq, T, axis=0).astype(np.float32)
    pos = np.arange(T) * (n - 1) / (T - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None, None].astype(np.float32)
    a, b = seq[i0], seq[i1]
    near = np.where(w[:, 0, 0] < 0.5, i0, i1)
    interp = a + (b - a) * w
    out = np.where(np.isnan(a) | np.isnan(b), seq[near], interp)
    return out.astype(np.float32)


class Segmenter:
    """Cuts a live stream of frames into one-sign segments.

    A segment starts when hands appear and ends when hands disappear for
    `end_gap_ms` (the signer drops the hands between signs) or after `max_ms`.
    """

    def __init__(self, layout: Layout, **overrides):
        cfg = dict(layout.segmenter)
        cfg.update(overrides)
        self.layout = layout
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.state = "idle"
        self.pre = deque(maxlen=self.cfg["pre_roll"] + 1)
        self.run = 0
        self.buf = []
        self.start_ts = 0.0
        self.last_hand_ts = 0.0

    def _present(self, frame: np.ndarray) -> bool:
        lay = self.layout
        return not (np.isnan(frame[lay.left_hand[0], 0]) and np.isnan(frame[lay.right_hand[0], 0]))

    def _finish(self):
        seg = np.stack(self.buf) if self.buf else None
        dur = self.last_hand_ts - self.start_ts
        self.reset()
        if seg is None:
            return None
        seg = trim_to_hands(seg, self.layout, self.cfg["trim_pad"])
        if len(seg) < self.cfg["min_frames"] or dur < self.cfg["min_ms"]:
            return None
        return seg

    def push(self, frame: np.ndarray, ts_ms: float):
        present = self._present(frame)
        if self.state == "idle":
            self.pre.append(frame)
            self.run = self.run + 1 if present else 0
            if self.run >= self.cfg["start_frames"]:
                self.state = "active"
                self.buf = list(self.pre)
                self.start_ts = ts_ms
                self.last_hand_ts = ts_ms
            return None
        self.buf.append(frame)
        if present:
            self.last_hand_ts = ts_ms
        if ts_ms - self.last_hand_ts >= self.cfg["end_gap_ms"]:
            return self._finish()
        if ts_ms - self.start_ts >= self.cfg["max_ms"]:
            return self._finish()
        return None
