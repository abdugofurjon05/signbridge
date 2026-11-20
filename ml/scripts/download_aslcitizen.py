"""Download ASL Citizen landmarks for our vocabulary and convert them to our layout.

ASL Citizen (Microsoft Research, 2023): 83k isolated-sign videos, 2.7k signs,
52 Deaf / hard-of-hearing signers. The videos are 43 GB, so we use a public copy
of the MediaPipe Holistic landmarks extracted from them (Hugging Face
`SorensenAI/asl-citizen-poses`, folder `poses_batches`, ~800 KB per clip) and the
official signer-independent train/val/test split (taken from the `samples.csv`
of `mage0001/ASLCitizen-3D`, which copies the three official split CSVs).

  python scripts/download_aslcitizen.py                       # vocabulary + _none
  python scripts/download_aslcitizen.py --none-glosses 0      # vocabulary only
  python scripts/download_aslcitizen.py --pretrain 1000        # PRETRAINING set (see below)

--pretrain N: N other signs, TRAIN-split clips only (so the val/test signers are never
seen), saved to data/pretrain/aslcitizen/train/<gloss>/. Used to pretrain our model on
many signs before fine-tuning it on our 41 classes (train.py --init). Raw .pose files
are deleted after conversion to save disk space.

What it does
  1. lists all pose files, keeps the glosses in aslcitizen_map.csv (-> our labels)
  2. picks `--none-glosses` OTHER signs (1 clip each) as the `_none` class, so the
     model learns to say "not one of my words" (synonyms of our words are excluded)
  3. downloads the .pose files to data/raw/aslcitizen_poses/ (skips existing)
  4. converts each to our landmark layout:  data/landmarks/aslcitizen/<split>/<label>/<id>.npy
     - points with confidence 0 -> NaN
     - x and y are divided by the video HEIGHT (aspect-correct, same as extractor.py
       and the extension), see Layout docstring
"""
import argparse
import csv
import io
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _path import ML_DIR, ROOT
from signbridge_ml.layout import Layout

POSE_REPO = "SorensenAI/asl-citizen-poses"
POSE_DIR = "poses_batches"
SPLIT_URL = "https://huggingface.co/datasets/mage0001/ASLCitizen-3D/resolve/main/samples.csv"
HF = "https://huggingface.co"

# Words whose signs look like (or mean the same as) one of ours. Glosses that
# contain any of these words are never used as `_none` examples.
NONE_EXCLUDE_WORDS = {
    "HI", "HELLO", "BYE", "GOODBYE", "YES", "NO", "NOT", "NONE", "PLEASE", "THANK", "THANKS", "SORRY",
    "APOLOGIZE", "REGRET", "EXCUSE", "OK", "OKAY", "HELP", "WAIT", "THINK", "UNDERSTAND", "MISUNDERSTAND",
    "KNOW", "DONT", "WHAT", "WHERE", "WHEN", "WHO", "WHY", "HOW", "ME", "I", "MY", "MINE", "MYSELF", "YOU",
    "YOUR", "YOURSELF", "WE", "US", "OUR", "NAME", "WORK", "MEET", "MEETING", "TIME", "TODAY", "NOW",
    "TOMORROW", "YESTERDAY", "GOOD", "BAD", "WANT", "NEED", "MUST", "SHOULD", "FINISH", "DONE", "LATER",
    "QUESTION", "SLOW", "REPEAT", "AGAIN", "DEAF", "FINE", "GREAT", "NICE", "W.H.A.T",
}


def http_get(url: str, tries: int = 4) -> bytes:
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # network hiccup -> retry
            last = e
    raise RuntimeError(f"download failed: {url}: {last}")


def list_pose_files(cache: Path) -> list[str]:
    """All file paths in poses_batches (cached in data/raw/aslcitizen_poses/files.txt)."""
    if cache.exists():
        return cache.read_text(encoding="utf-8").splitlines()
    from huggingface_hub import HfApi

    print("listing pose files on the Hugging Face Hub (one time, ~1 min)...")
    files = [f.path for f in HfApi().list_repo_tree(POSE_REPO, path_in_repo=POSE_DIR, repo_type="dataset",
                                                     recursive=True) if f.path.endswith(".pose")]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(files), encoding="utf-8")
    return files


def load_splits(cache: Path) -> dict[str, str]:
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(http_get(SPLIT_URL))
    with open(cache, newline="", encoding="utf-8") as f:
        return {r["sample_id"]: r["split"] for r in csv.DictReader(f)}


def gloss_of(sample_id: str) -> str:
    return sample_id.split("-", 1)[1] if "-" in sample_id else sample_id


def gloss_words(gloss: str) -> set[str]:
    g = re.sub(r"^seed", "", gloss)
    return {re.sub(r"[^A-Z.]", "", w.upper()) for w in re.split(r"[ _]+", g) if w}


def pose_to_layout(raw: bytes, layout: Layout) -> np.ndarray:
    """MediaPipe Holistic .pose file -> (T, P, 3) in our layout, NaN = missing."""
    from pose_format import Pose

    pose = Pose.read(raw)
    hdr = pose.header
    H = float(hdr.dimensions.height or 1)
    comp_off, off = {}, 0
    for c in hdr.components:
        comp_off[c.name] = off
        off += len(c.points)
    data = np.asarray(pose.body.data.data[:, 0], dtype=np.float32)       # (T, N, D) first person
    conf = np.asarray(pose.body.confidence[:, 0], dtype=np.float32)      # (T, N)
    names = {"left_hand": "LEFT_HAND_LANDMARKS", "right_hand": "RIGHT_HAND_LANDMARKS",
             "pose": "POSE_LANDMARKS", "face": "FACE_LANDMARKS"}
    idx = []
    for g in layout.groups:
        base = comp_off[names[g["name"]]]
        idx.extend(base + k for k in g["indices"])
    idx = np.array(idx)
    xyz = np.full((data.shape[0], len(idx), 3), np.nan, np.float32)
    d = min(3, data.shape[2])
    xyz[..., :d] = data[:, idx, :d]
    xyz[..., :2] /= H                       # pixels -> units of image height (aspect-correct)
    if d == 3:
        xyz[..., 2] /= H
    xyz[conf[:, idx] <= 0] = np.nan
    return xyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=str(ML_DIR / "aslcitizen_map.csv"), help="csv: ASL Citizen gloss,our label")
    ap.add_argument("--none-glosses", type=int, default=800, help="how many other signs to use as _none")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "aslcitizen_poses"))
    ap.add_argument("--out", default=str(ROOT / "data" / "landmarks" / "aslcitizen"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrain", type=int, default=0, help="download N other signs (train split) for pretraining")
    a = ap.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    mapping = {}
    with open(a.map, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip() and not row[0].startswith("#"):
                mapping[row[0].strip()] = row[1].strip()

    files = list_pose_files(raw / "files.txt")
    splits = load_splits(raw / "splits.csv")
    by_gloss: dict[str, list[str]] = {}
    for p in files:
        sid = Path(p).stem
        if sid in splits:
            by_gloss.setdefault(gloss_of(sid), []).append(p)

    if a.pretrain:
        return pretrain(a, raw, by_gloss, splits, mapping)

    jobs = []  # (repo path, label)
    for gloss, label in mapping.items():
        for g in (gloss, f"seed{gloss}"):
            jobs += [(p, label) for p in by_gloss.get(g, [])]
    missing = [g for g in mapping if g not in by_gloss]
    if missing:
        print(f"[warn] glosses not found in ASL Citizen: {missing}")

    if a.none_glosses:
        rng = random.Random(a.seed)
        excl = set(mapping) | {f"seed{g}" for g in mapping}
        cands = sorted(g for g in by_gloss
                       if g not in excl and not g.startswith("seed") and not (gloss_words(g) & NONE_EXCLUDE_WORDS))
        chosen = rng.sample(cands, min(a.none_glosses, len(cands)))
        jobs += [(rng.choice(by_gloss[g]), "_none") for g in chosen]
        (raw.parent / "aslcitizen_none_glosses.json").write_text(json.dumps(sorted(chosen), indent=1))
        print(f"_none: {len(chosen)} other signs (of {len(cands)} allowed), list in data/raw/aslcitizen_none_glosses.json")

    layout = Layout()

    def work(job):
        p, label = job
        sid = Path(p).stem
        dst = out / splits[sid] / label / f"{sid}.npy"
        if dst.exists():
            return "skip"
        local = raw / "files" / Path(p).name
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            url = f"{HF}/datasets/{POSE_REPO}/resolve/main/{urllib.request.quote(p)}"
            tmp = local.with_suffix(".part")
            tmp.write_bytes(http_get(url))
            tmp.replace(local)
        seq = pose_to_layout(local.read_bytes(), layout)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, seq)
        return "ok"

    print(f"{len(jobs)} clips to download/convert")
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for _ in ex.map(work, jobs):
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}")
    print(f"done -> {out}")


def pretrain(a, raw, by_gloss, splits, mapping):
    rng = random.Random(a.seed + 1)
    cands = sorted(g for g in by_gloss if not g.startswith("seed") and g not in mapping)
    chosen = sorted(rng.sample(cands, min(a.pretrain, len(cands)))) + sorted(mapping)
    out = ROOT / "data" / "pretrain" / "aslcitizen" / "train"
    jobs = [(p, re.sub(r"[^A-Za-z0-9_-]", "_", g)) for g in chosen for p in by_gloss[g] if splits[Path(p).stem] == "train"]
    layout = Layout()

    def work(job):
        p, label = job
        dst = out / label / f"{Path(p).stem}.npy"
        if dst.exists():
            return
        url = f"{HF}/datasets/{POSE_REPO}/resolve/main/{urllib.request.quote(p)}"
        seq = pose_to_layout(http_get(url), layout)      # kept in memory only, raw file not stored
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, seq.astype(np.float16))              # half precision: 4x smaller, enough for landmarks

    print(f"pretraining set: {len(chosen)} signs, {len(jobs)} train-split clips -> {out}")
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for _ in ex.map(work, jobs):
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
