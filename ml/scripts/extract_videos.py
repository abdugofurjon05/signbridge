"""Turn videos into landmark files (.npy, shape (T, P, 3), NaN = missing).

Mode 1 - folder of your own recordings (output of record.py):
  python scripts/extract_videos.py --root data/videos --source own
  expects  <root>/<signer>/<label>/*.mp4

Mode 2 - any public video dataset (WLASL, Slovo, ...) described by a CSV:
  python scripts/extract_videos.py --csv slovo.csv --source slovo
  CSV columns: path,label,signer   (optional: start_frame,end_frame)

Output: data/landmarks/<source>/<signer>/<label>/<video name>.npy
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _path import ROOT
from signbridge_ml.extractor import extract_video
from signbridge_ml.layout import Layout


def _job(args):
    video, out, start, end = args
    if out.exists():
        return str(out), "skip"
    layout = Layout()
    seq = extract_video(video, layout, start_frame=start, end_frame=end)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, seq)
    hands = layout.hand_present(seq).mean() if len(seq) else 0
    return str(out), f"{len(seq)} frames, hands in {hands:.0%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="folder <signer>/<label>/*.mp4")
    ap.add_argument("--csv", help="csv with path,label,signer[,start_frame,end_frame]")
    ap.add_argument("--source", default="own")
    ap.add_argument("--out", default=str(ROOT / "data" / "landmarks"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out_root = Path(a.out) / a.source
    jobs = []
    if a.root:
        for v in sorted(Path(a.root).glob("*/*/*")):
            if v.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
                continue
            signer, label = v.parent.parent.name, v.parent.name
            jobs.append((str(v), out_root / signer / label / (v.stem + ".npy"), None, None))
    elif a.csv:
        base = Path(a.csv).parent
        with open(a.csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v = Path(r["path"])
                v = v if v.is_absolute() else base / v
                s = int(r["start_frame"]) if r.get("start_frame") else None
                e = int(r["end_frame"]) if r.get("end_frame") else None
                jobs.append((str(v), out_root / r["signer"] / r["label"] / (v.stem + ".npy"), s, e))
    else:
        ap.error("give --root or --csv")

    print(f"{len(jobs)} videos")
    with ProcessPoolExecutor(a.workers) as ex:
        for out, msg in ex.map(_job, jobs):
            print(out, msg)


if __name__ == "__main__":
    main()
