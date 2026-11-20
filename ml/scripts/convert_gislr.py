"""Convert the Kaggle "Google - Isolated Sign Language Recognition" (ASL, 250 signs)
landmark dataset to our layout. No video processing needed - landmarks are already there.

  kaggle competitions download -c asl-signs   (then unzip to data/raw/asl-signs)
  python scripts/convert_gislr.py --src ../data/raw/asl-signs --signs gislr_signs.txt

--signs: only keep these labels (one per line, GISLR spelling e.g. "hello", "thankyou").
--max-per-sign: at most this many clips per sign (default 150).
Output: data/landmarks/gislr/<participant>/<sign>/<sequence_id>.npy

Optional source (needs a Kaggle account + accepting the competition rules).
GISLR coordinates are 0..1 of width/height; the phone videos were portrait, so x is
multiplied by --aspect (default 9/16) to match our "units of image height" convention.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _path import ROOT
from signbridge_ml.layout import HOLISTIC_OFFSETS, Layout


def load_parquet(path: Path) -> np.ndarray:
    df = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = np.sort(df["frame"].unique())
    fi = np.searchsorted(frames, df["frame"].values)
    gi = df["type"].map(HOLISTIC_OFFSETS).values + df["landmark_index"].values
    arr = np.full((len(frames), 543, 3), np.nan, np.float32)
    arr[fi, gi] = df[["x", "y", "z"]].values.astype(np.float32)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--signs", help="file with labels to keep (default: all 250)")
    ap.add_argument("--out", default=str(ROOT / "data" / "landmarks" / "gislr"))
    ap.add_argument("--aspect", type=float, default=9 / 16, help="video width/height of the source")
    ap.add_argument("--max-per-sign", type=int, default=150,
                    help="limit clips per sign so Kaggle signs don't outnumber your own recordings")
    a = ap.parse_args()
    src = Path(a.src)
    meta = pd.read_csv(src / "train.csv")
    if a.signs:
        keep = {l.strip() for l in Path(a.signs).read_text().splitlines() if l.strip() and not l.startswith("#")}
        missing = keep - set(meta["sign"])
        if missing:
            print(f"[warn] not in GISLR: {sorted(missing)}")
        meta = meta[meta["sign"].isin(keep)]
    meta = meta.sample(frac=1, random_state=0).groupby("sign").head(a.max_per_sign)
    print(f"{len(meta)} sequences, {meta['sign'].nunique()} signs (max {a.max_per_sign} per sign)")
    layout = Layout()
    out = Path(a.out)
    for i, r in enumerate(meta.itertuples()):
        dst = out / str(r.participant_id) / r.sign / f"{r.sequence_id}.npy"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        seq = layout.from_holistic543(load_parquet(src / r.path))
        seq[..., 0] *= a.aspect
        seq[..., 2] *= a.aspect
        np.save(dst, seq)
        if i % 500 == 0:
            print(f"{i}/{len(meta)}")
    print("done")


if __name__ == "__main__":
    main()
