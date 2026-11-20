"""Non-deep-learning baselines on the SAME splits and metrics as train.py.

  python scripts/baselines.py

  majority   always predicts the most frequent training label (the floor)
  logreg     logistic regression on clip summary features
  rf         random forest on the same features

Clip summary features: our Preprocess (body-centred, shoulder-scaled landmarks,
velocities, hand shapes) per frame, then mean / std / min / max over time.
These models use scikit-learn (reused library); the feature pipeline is ours.
Writes runs/baseline_<name>/report.json.
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _path import ROOT
from signbridge_ml.data import SignDataset, read_index
from signbridge_ml.layout import Layout
from signbridge_ml.model import Preprocess


def features(rows, labels, layout, root):
    ds = SignDataset(rows, labels, layout, root, train=False)
    pre = Preprocess(layout).eval()
    X, y = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            x, lab = ds[i]
            f = pre(torch.from_numpy(x)[None])[0].numpy()          # (T, F)
            X.append(np.concatenate([f.mean(0), f.std(0), f.min(0), f.max(0)]))
            y.append(lab)
    return np.stack(X), np.array(y)


def metrics(y, pred, labels):
    n = len(labels)
    cm = np.zeros((n, n), np.int64)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(sup, 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
    return {"n": int(len(y)), "top1": float((y == pred).mean()), "top5": None,
            "macro_f1": float(f1[sup > 0].mean()),
            "per_class": {labels[c]: round(float(rec[c]), 3) for c in range(n) if sup[c]},
            "confusion_matrix": cm.tolist()}


def main():
    layout = Layout()
    index = ROOT / "data" / "index.csv"
    rows = read_index(index)
    labels = sorted({r["label"] for r in rows})
    root = index.parent
    split = lambda name: [r for r in rows if r["split"] == name]
    train_rows, val_rows = split("train"), split("val")
    test_names = sorted({r["split"] for r in rows if r["split"].startswith("test")})
    print("computing features...")
    Xtr, ytr = features(train_rows, labels, layout, root)
    Xva, yva = features(val_rows, labels, layout, root)
    tests = {t: features(split(t), labels, layout, root) for t in test_names}
    print(f"features: {Xtr.shape[1]} per clip, train {len(ytr)}")

    majority = Counter(ytr.tolist()).most_common(1)[0][0]
    models = {
        "majority": None,
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
        "rf": RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0),
    }
    for name, m in models.items():
        t0 = time.time()
        if m is None:
            predict = lambda X: np.full(len(X), majority)
        else:
            m.fit(Xtr, ytr)
            predict = m.predict
        report = {"args": {"arch": name}, "labels": labels, "train_clips": len(ytr),
                  "val": metrics(yva, predict(Xva), labels),
                  "tests": {t: metrics(y, predict(X), labels) for t, (X, y) in tests.items()},
                  "train_minutes": round((time.time() - t0) / 60, 1)}
        out = ROOT / "runs" / f"baseline_{name}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=1))
        print(f"{name:9s} val {report['val']['top1']:.3f}  " +
              "  ".join(f"{t} {v['top1']:.3f}" for t, v in report["tests"].items()))


if __name__ == "__main__":
    main()
