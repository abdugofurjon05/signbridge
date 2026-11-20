"""Download the WLASL videos of our vocabulary (raw RGB videos, ~100 different signers).

WLASL (Li et al., WACV 2020) is a word-level ASL video dataset. Most original
links are dead, so we use the Hugging Face mirror `Voxel51/WLASL` (11,980 videos)
and the official annotation file WLASL_v0.3.json (sign boundaries, signer id, split).

Unlike ASL Citizen (landmarks given), these are VIDEOS: we extract the landmarks
ourselves with the same MediaPipe Tasks models the Chrome extension uses, so this
data looks exactly like what the extension sees live.

  python scripts/download_wlasl.py
  python scripts/extract_videos.py --csv ../data/raw/wlasl/wlasl_subset.csv --source wlasl

Writes data/raw/wlasl/videos/<id>.mp4, data/raw/wlasl/wlasl_subset.csv and
data/landmarks/wlasl/splits.csv (WLASL train/val -> our "train", WLASL test -> "test_wlasl").
"""
import argparse
import csv
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _path import ROOT

MIRROR = "https://huggingface.co/datasets/Voxel51/WLASL/resolve/main"
ANNOT = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"

# WLASL gloss -> our label
WLASL_MAP = {
    "hello": "HELLO", "bye": "GOODBYE", "yes": "YES", "no": "NO", "please": "PLEASE", "thank you": "THANK-YOU",
    "sorry": "SORRY", "ok": "OK", "okay": "OK", "help": "HELP", "wait": "WAIT", "think": "THINK",
    "understand": "UNDERSTAND", "know": "KNOW", "what": "WHAT", "where": "WHERE", "when": "WHEN", "who": "WHO",
    "why": "WHY", "how": "HOW", "me": "ME", "you": "YOU", "we": "WE", "name": "NAME", "work": "WORK",
    "meeting": "MEETING", "time": "TIME", "today": "TODAY", "tomorrow": "TOMORROW", "yesterday": "YESTERDAY",
    "good": "GOOD", "bad": "BAD", "want": "WANT", "need": "NEED", "finish": "FINISH", "later": "LATER",
    "slow": "SLOW", "again": "REPEAT", "deaf": "DEAF",
}


def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "wlasl"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    raw = Path(a.raw)
    (raw / "videos").mkdir(parents=True, exist_ok=True)

    annot_p, samples_p = raw / "WLASL_v0.3.json", raw / "samples.json"
    if not annot_p.exists():
        annot_p.write_bytes(get(ANNOT))
    if not samples_p.exists():
        print("downloading mirror index (10 MB)...")
        samples_p.write_bytes(get(f"{MIRROR}/samples.json"))
    annot = json.loads(annot_p.read_text(encoding="utf-8"))
    mirror = {Path(s["filepath"]).stem: s["filepath"] for s in json.loads(samples_p.read_text(encoding="utf-8"))["samples"]}

    rows = []
    for entry in annot:
        label = WLASL_MAP.get(entry["gloss"])
        if not label:
            continue
        for inst in entry["instances"]:
            vid = inst["video_id"]
            if vid not in mirror:
                continue
            start = max(0, int(inst["frame_start"]) - 1)               # WLASL frames are 1-based
            end = int(inst["frame_end"]) - 1 if int(inst["frame_end"]) > 0 else ""
            rows.append({"path": f"videos/{vid}.mp4", "label": label, "signer": f"s{inst['signer_id']}",
                         "start_frame": start, "end_frame": end, "remote": mirror[vid],
                         "split": "test_wlasl" if inst["split"] == "test" else "train"})

    def fetch(r):
        dst = raw / r["path"]
        if not dst.exists():
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(get(f"{MIRROR}/{r['remote']}"))
            tmp.replace(dst)

    print(f"{len(rows)} videos, {len({r['label'] for r in rows})} labels")
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(fetch, rows))

    with open(raw / "wlasl_subset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "signer", "start_frame", "end_frame"])
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in rows)
    split_file = ROOT / "data" / "landmarks" / "wlasl" / "splits.csv"
    split_file.parent.mkdir(parents=True, exist_ok=True)
    with open(split_file, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "split"])
        for r in rows:
            w.writerow([Path(r["path"]).stem, r["split"]])
    print(f"-> {raw / 'wlasl_subset.csv'} and {split_file}")


if __name__ == "__main__":
    main()
