"""Figures for the report/slides: dataset statistics and preprocessing before/after.

  python scripts/visualize_data.py                # uses data/index.csv
  python scripts/visualize_data.py --label HELLO

Writes to results/:
  data_per_label.png      clips per sign and source
  data_lengths.png        clip length histogram per source
  prep_before_after.png   one clip: raw MediaPipe coordinates -> trimmed + resampled -> body-normalised
  augmentation.png        the same clip after 5 random augmentations
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from _path import ROOT
from signbridge_ml.data import Augmenter, read_index
from signbridge_ml.layout import Layout
from signbridge_ml.model import Preprocess
from signbridge_ml.sequence import resample, trim_to_hands

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw_frame(ax, fr, layout, color_alpha=1.0):
    """fr: (P, 2)"""
    for hand, c in ((layout.left_hand, "#d62728"), (layout.right_hand, "#2ca02c")):
        h = fr[hand]
        for a, b in HAND_EDGES:
            if not np.isnan(h[a, 0]) and not np.isnan(h[b, 0]):
                ax.plot([h[a, 0], h[b, 0]], [h[a, 1], h[b, 1]], c=c, lw=1, alpha=color_alpha)
    pose_off = layout.offsets["pose"]
    pose = fr[pose_off:pose_off + 7]
    for a, b in ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6)):
        if not np.isnan(pose[a, 0]) and not np.isnan(pose[b, 0]):
            ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], c="#1f77b4", lw=1.5, alpha=color_alpha)
    face = fr[layout.face]
    ax.scatter(face[:, 0], face[:, 1], s=2, c="#ff7f0e", alpha=color_alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data" / "index.csv"))
    ap.add_argument("--label", default="HELLO")
    a = ap.parse_args()
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    layout = Layout()
    rows = read_index(a.index)
    root = Path(a.index).parent

    # ---- dataset statistics
    per = defaultdict(Counter)
    for r in rows:
        per[r["label"]][r["source"]] += 1
    labels = sorted(per, key=lambda l: -sum(per[l].values()))
    sources = sorted({r["source"] for r in rows})
    fig, ax = plt.subplots(figsize=(12, 4))
    bottom = np.zeros(len(labels))
    for s, c in zip(sources, ["#2a78d6", "#e8a33d", "#3aa76d", "#9467bd"]):
        v = np.array([per[l][s] for l in labels])
        ax.bar(labels, v, bottom=bottom, label=s, color=c)
        bottom += v
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_ylabel("clips"); ax.legend(); ax.set_title(f"Clips per sign ({len(rows)} clips after cleaning)")
    fig.tight_layout(); fig.savefig(res / "data_per_label.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for s in sources:
        ax.hist([int(r["frames"]) for r in rows if r["source"] == s], bins=40, alpha=0.6, label=s)
    ax.set_xlabel("frames per clip (before resampling to 48)"); ax.set_ylabel("clips"); ax.legend()
    fig.tight_layout(); fig.savefig(res / "data_lengths.png", dpi=150); plt.close(fig)

    # ---- one clip before / after
    r = next((r for r in rows if r["label"] == a.label and r["source"] == "aslcitizen"), rows[0])
    raw = np.load(root / r["path"])
    trimmed = trim_to_hands(raw, layout, layout.segmenter["trim_pad"])
    res48 = resample(trimmed, layout.num_frames)
    feats = Preprocess(layout)(torch.from_numpy(res48)[None])[0].numpy()
    P = layout.num_points
    norm = feats[:, :P * 2].reshape(-1, P, 2)
    norm = np.where(norm == 0, np.nan, norm)

    fig, axs = plt.subplots(1, 3, figsize=(14, 5))
    hand_idx = np.flatnonzero(layout.hand_present(raw))
    mid = int(hand_idx[len(hand_idx) // 2]) if len(hand_idx) else len(raw) // 2
    draw_frame(axs[0], raw[mid, :, :2], layout)
    axs[0].set_title(f"1) raw MediaPipe, frame {mid}/{len(raw)}\n(x, y in units of image height)")
    for t in range(0, layout.num_frames, 6):
        draw_frame(axs[1], res48[t, :, :2], layout, color_alpha=0.25 + 0.75 * t / layout.num_frames)
    axs[1].set_title(f"2) trimmed to hands ({len(trimmed)} frames)\nresampled to {layout.num_frames}, every 6th frame shown")
    draw_frame(axs[2], norm[layout.num_frames // 2], layout)
    axs[2].set_title("3) model input: centred on shoulders,\nscaled by shoulder width (inside the ONNX model)")
    for ax in axs:
        ax.invert_yaxis(); ax.set_aspect("equal")
    fig.suptitle(f"Preprocessing one clip of {r['label']} ({r['path']})")
    fig.tight_layout(); fig.savefig(res / "prep_before_after.png", dpi=150); plt.close(fig)

    aug = Augmenter(layout, np.random.default_rng(1))
    fig, axs = plt.subplots(1, 6, figsize=(18, 3.6))
    draw_frame(axs[0], res48[layout.num_frames // 2, :, :2], layout)
    axs[0].set_title("original")
    for i in range(1, 6):
        s = resample(aug(trimmed), layout.num_frames)
        draw_frame(axs[i], s[layout.num_frames // 2, :, :2], layout)
        axs[i].set_title(f"augmented #{i}")
    for ax in axs:
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Augmentation: mirror, rotate, scale, stretch, shift, jitter, dropped frames / hands")
    fig.tight_layout(); fig.savefig(res / "augmentation.png", dpi=150); plt.close(fig)

    clean = root / "clean_report.json"
    if clean.exists():
        print("cleaning:", json.loads(clean.read_text())["dropped"])
    print(f"figures -> {res}")


if __name__ == "__main__":
    main()
