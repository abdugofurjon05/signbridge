"""Clean the landmark data and write data/index.csv (path,label,signer,source,frames,split).

  python scripts/build_index.py --labels vocab.txt
  python scripts/build_index.py --labels vocab.txt --test-signers own:ali     # one teammate = test only

Folder layout it expects:  data/landmarks/<source>/<group>/<label>/<clip>.npy
  aslcitizen: <group> is the official split (train / val / test, signer-independent)
  wlasl:      <group> is the signer, data/landmarks/wlasl/splits.csv gives the split per clip
  own:        <group> is the teammate (record.py); always "train" unless in --test-signers

Cleaning rules (each dropped clip is counted in data/clean_report.json):
  too_short      fewer than --min-frames frames in total
  no_hands       hands visible in fewer than --min-hand-frames frames
  no_body        both shoulders missing in more than half of the frames (no body reference)
  bad_values     coordinates far outside the image (broken tracking)
  rare_label     label has fewer than --min-per-class clips left
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from _path import ROOT
from signbridge_ml.layout import Layout


def check_clip(seq: np.ndarray, layout: Layout, a) -> str | None:
    if len(seq) < a.min_frames:
        return "too_short"
    hands = layout.hand_present(seq)
    if hands.sum() < a.min_hand_frames:
        return "no_hands"
    sh = ~np.isnan(seq[:, [layout.left_shoulder, layout.right_shoulder], 0]).any(1)
    if sh.mean() < 0.5:
        return "no_body"
    xy = seq[..., :2]
    if np.nanmax(np.abs(xy)) > 5:
        return "bad_values"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "landmarks"))
    ap.add_argument("--out", default=str(ROOT / "data" / "index.csv"))
    ap.add_argument("--labels", help="only keep these labels")
    ap.add_argument("--map", help="csv source_label,label for renaming")
    ap.add_argument("--test-signers", default="", help="e.g. own:ali  -> split test_own")
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--min-hand-frames", type=int, default=4)
    ap.add_argument("--min-per-class", type=int, default=5)
    a = ap.parse_args()
    root = Path(a.root)
    layout = Layout()
    rename = {}
    if a.map:
        with open(a.map, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0] and not row[0].startswith("#"):
                    rename[row[0].strip()] = row[1].strip()
    keep = None
    if a.labels:
        keep = {l.strip() for l in Path(a.labels).read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")}
    test_signers = {s for s in a.test_signers.split(",") if s}

    split_files = {}
    for sf in root.glob("*/splits.csv"):
        with open(sf, newline="", encoding="utf-8") as f:
            split_files[sf.parent.name] = {r["file"]: r["split"] for r in csv.DictReader(f)}

    rows, dropped, examples = [], Counter(), defaultdict(list)
    for p in sorted(root.glob("*/*/*/*.npy")):
        source, group, label = p.parts[-4], p.parts[-3], p.parts[-2]
        label = rename.get(label, label)
        if keep is not None and label not in keep:
            continue
        seq = np.load(p)
        why = check_clip(seq, layout, a)
        if why:
            dropped[why] += 1
            if len(examples[why]) < 5:
                examples[why].append(str(p.relative_to(root.parent)))
            continue
        if source == "aslcitizen":
            signer, split = f"aslcitizen:{group}", group
        else:
            signer = f"{source}:{group}"
            split = split_files.get(source, {}).get(p.stem, "train")
            if signer in test_signers:
                split = f"test_{source}"
        rows.append({"path": str(p.relative_to(root.parent)).replace("\\", "/"), "label": label,
                     "signer": signer, "source": source, "frames": len(seq), "split": split})

    counts = Counter(r["label"] for r in rows)
    rare = {l for l, c in counts.items() if c < a.min_per_class}
    dropped["rare_label"] += sum(counts[l] for l in rare)
    rows = [r for r in rows if r["label"] not in rare]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "signer", "source", "frames", "split"])
        w.writeheader()
        w.writerows(rows)

    table = defaultdict(Counter)
    for r in rows:
        table[r["label"]][r["split"]] += 1
    splits = sorted({r["split"] for r in rows})
    report = {
        "kept": len(rows), "dropped": dict(dropped), "dropped_examples": dict(examples),
        "per_split": dict(Counter(r["split"] for r in rows)), "per_source": dict(Counter(r["source"] for r in rows)),
        "per_label": {l: dict(table[l]) for l in sorted(table)},
        "frames_mean": float(np.mean([r["frames"] for r in rows])) if rows else 0,
    }
    (Path(a.out).parent / "clean_report.json").write_text(json.dumps(report, indent=2))
    print(f"{len(rows)} clips kept, dropped: {dict(dropped) or 'none'} -> {a.out}")
    print(f"{'label':16s} " + " ".join(f"{s:>10s}" for s in splits))
    for l in sorted(table, key=lambda l: -sum(table[l].values())):
        print(f"{l:16s} " + " ".join(f"{table[l][s]:10d}" for s in splits))
    if rare:
        print(f"[warn] dropped labels with < {a.min_per_class} clips: {sorted(rare)}")


if __name__ == "__main__":
    main()
