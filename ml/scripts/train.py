"""Train one sign classifier and evaluate it on the held-out test sets.

  python scripts/train.py --arch convtx --out ../runs/convtx
  python scripts/train.py --arch gru    --out ../runs/gru
  python scripts/train.py --arch convtx --no-aug --out ../runs/convtx_noaug
  python scripts/train.py --arch convtx --sources aslcitizen --out ../runs/convtx_asl_only

Pretraining + fine-tuning (transfer learning, still our own model):
  python scripts/train.py --index ../data/pretrain_index.csv --arch convtx --epochs 60 --out ../runs/pretrain_convtx
  python scripts/train.py --arch convtx --init ../runs/pretrain_convtx/best.pt --out ../runs/convtx_ft

Splits come from the `split` column of data/index.csv (see build_index.py):
  train       -> training
  val         -> choosing the best epoch (ASL Citizen official val signers)
  test*       -> final numbers only (ASL Citizen official TEST signers never seen in training;
                 test_wlasl = WLASL test videos, extracted by our own MediaPipe pipeline)

Outputs in --out:
  best.pt         checkpoint with the best val accuracy
  history.json    loss / accuracy per epoch (for the training-curve plot)
  report.json     val + test metrics, per-class accuracy, confusions, size, CPU latency
"""
import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from _path import ROOT
from signbridge_ml.data import SignDataset, read_index, split_by_signer
from signbridge_ml.layout import Layout
from signbridge_ml.model import ARCHS, build_model


class TorchDS(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return torch.from_numpy(x), y


@torch.no_grad()
def evaluate(model, loader, device, labels):
    """top-1, top-5, macro F1, per-class accuracy and the most common confusions."""
    model.eval()
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    top5 = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(1)
        top5 += (logits.topk(min(5, n), 1).indices == y[:, None]).any(1).sum().item()
        total += len(y)
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
    if total == 0:
        return None
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(support, 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
    present = support > 0
    conf = Counter({(labels[t], labels[p]): int(cm[t, p]) for t in range(n) for p in range(n) if t != p and cm[t, p]})
    return {
        "n": int(total),
        "top1": float(tp.sum() / total),
        "top5": float(top5 / total),
        "macro_f1": float(f1[present].mean()),
        "per_class": {labels[c]: round(float(rec[c]), 3) for c in range(n) if present[c]},
        "top_confusions": [[t, p, c] for (t, p), c in conf.most_common(15)],
        "confusion_matrix": cm.tolist(),
    }


def cpu_latency_ms(model, layout, runs=50):
    m = model.to("cpu").eval()
    x = torch.rand(1, layout.num_frames, layout.num_points, 3)
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            m(x)
    return (time.perf_counter() - t0) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data" / "index.csv"))
    ap.add_argument("--arch", default="convtx", choices=sorted(ARCHS))
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=2, help="convtx only: number of (3 conv + 1 attention) stages")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-aug", action="store_true", help="turn data augmentation off")
    ap.add_argument("--drop-face", action="store_true", help="ignore face landmarks (faster in the browser)")
    ap.add_argument("--sources", default="", help="only train on these sources, e.g. aslcitizen or aslcitizen,wlasl")
    ap.add_argument("--val-signers", default="", help="only if index.csv has no split column")
    ap.add_argument("--init", default="", help="start from this checkpoint (pretrained); the classifier head is new")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs" / "convtx"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    layout = Layout()
    rows = read_index(a.index)
    labels = sorted({r["label"] for r in rows})
    sources = {s for s in a.sources.split(",") if s}

    if "split" in rows[0]:
        train_rows = [r for r in rows if r["split"] == "train" and (not sources or r["source"] in sources)]
        val_rows = [r for r in rows if r["split"] == "val"]
        tests = defaultdict(list)
        for r in rows:
            if r["split"].startswith("test"):
                tests[r["split"]].append(r)
        if not val_rows:  # e.g. the pretraining index: hold out 5% of the training clips
            rng = np.random.default_rng(a.seed)
            pick = set(rng.choice(len(train_rows), max(1, len(train_rows) // 20), replace=False).tolist())
            val_rows = [r for i, r in enumerate(train_rows) if i in pick]
            train_rows = [r for i, r in enumerate(train_rows) if i not in pick]
    else:  # old index without split column: hold out whole signers
        train_rows, val_rows, _ = split_by_signer(rows, [s for s in a.val_signers.split(",") if s], seed=a.seed)
        tests = {}
    print(f"device={device}  classes={len(labels)}  train={len(train_rows)}  val={len(val_rows)}  "
          + "  ".join(f"{k}={len(v)}" for k, v in sorted(tests.items())))
    missing = set(labels) - {r["label"] for r in train_rows}
    if missing:
        print(f"[warn] labels with no training clips: {sorted(missing)}")

    data_root = Path(a.index).parent
    mk = lambda rs, train: TorchDS(SignDataset(rs, labels, layout, data_root, train=train, seed=a.seed,
                                               augment=not a.no_aug, drop_face=a.drop_face))
    train_dl = DataLoader(mk(train_rows, True), a.bs, shuffle=True, num_workers=a.workers,
                          drop_last=len(train_rows) > a.bs, persistent_workers=a.workers > 0)
    val_dl = DataLoader(mk(val_rows, False), 256, shuffle=False)
    test_dls = {k: DataLoader(mk(v, False), 256, shuffle=False) for k, v in sorted(tests.items())}

    model_kw = {"dim": a.dim}
    if a.arch == "convtx":
        model_kw["depth"] = a.depth
    model = build_model(a.arch, layout, len(labels), **model_kw).to(device)
    if a.init:
        init = torch.load(a.init, map_location="cpu", weights_only=False)
        own = model.state_dict()
        keep = {k: v for k, v in init["state_dict"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep, strict=False)
        print(f"init from {a.init}: {len(keep)}/{len(own)} tensors loaded (new: {sorted(set(own) - set(keep))})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"arch={a.arch}  params: {n_params / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * max(1, len(train_dl))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best, best_ep, history = -1.0, 0, []
    t_start = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        val = evaluate(model, val_dl, device, labels)
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), "train_acc": correct / max(n, 1),
                        "val_top1": val["top1"], "val_top5": val["top5"]})
        if ep % 5 == 0 or ep == 1 or val["top1"] > best:
            print(f"ep {ep:3d}  loss {tot / max(n, 1):.3f}  train {correct / max(n, 1):.3f}  "
                  f"val top1 {val['top1']:.3f}  top5 {val['top5']:.3f}  ({time.time() - t0:.1f}s)")
        if val["top1"] > best:
            best, best_ep = val["top1"], ep
            torch.save({"arch": a.arch, "model_kw": model_kw, "labels": labels, "layout_version": layout.version,
                        "state_dict": model.state_dict(), "val_acc": best, "epoch": ep,
                        "use_face": not a.drop_face}, out / "best.pt")
    train_minutes = (time.time() - t_start) / 60
    (out / "history.json").write_text(json.dumps(history, indent=1))

    # ---- final evaluation of the best checkpoint
    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    report = {
        "args": vars(a), "labels": labels, "params": n_params, "best_epoch": best_ep,
        "train_clips": len(train_rows), "train_minutes": round(train_minutes, 1),
        "size_mb": round(n_params * 4 / 1e6, 2),
        "val": evaluate(model, val_dl, device, labels),
        "tests": {k: evaluate(model, dl, device, labels) for k, dl in test_dls.items()},
    }
    report["cpu_latency_ms"] = round(cpu_latency_ms(model, layout), 2)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    msg = "  ".join(f"{k}: top1 {v['top1']:.3f} f1 {v['macro_f1']:.3f}" for k, v in report["tests"].items() if v)
    print(f"best epoch {best_ep}: val top1 {best:.3f} | {msg} | {report['cpu_latency_ms']} ms/sign on CPU")
    print(f"-> {out / 'best.pt'}, {out / 'report.json'}")


if __name__ == "__main__":
    main()
