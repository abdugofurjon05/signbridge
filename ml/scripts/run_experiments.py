"""Run every experiment of the comparison table, then summarise them.

  python scripts/run_experiments.py              # runs what is missing, then writes results/
  python scripts/run_experiments.py --only E07   # one experiment
  python scripts/run_experiments.py --summary    # only rebuild results/ from runs/

All rows use the same test set (ASL Citizen official test signers, never seen in
training) and the same metrics, so the comparison is fair (guidelines, Section 03).
The final model is chosen by VALIDATION accuracy, never by test accuracy.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from _path import ML_DIR, ROOT

PY = sys.executable
RUNS = ROOT / "runs"

# id: (run folder, what changed, data, command)
EXPERIMENTS = {
    "E01": ("baseline_majority", "Most frequent class", "ASL Citizen + WLASL", None),
    "E02": ("baseline_logreg", "Logistic regression on clip statistics", "ASL Citizen + WLASL", None),
    "E03": ("baseline_rf", "Random forest on clip statistics", "ASL Citizen + WLASL", None),
    "E04": ("mlp", "Own MLP, frame features pooled (no time order)", "ASL Citizen + WLASL", ["--arch", "mlp", "--dim", "256"]),
    "E05": ("gru", "Own bidirectional GRU (2 layers)", "ASL Citizen + WLASL", ["--arch", "gru"]),
    "E06": ("convtx_noaug", "Own Conv1D+Transformer, NO augmentation", "ASL Citizen + WLASL", ["--arch", "convtx", "--no-aug"]),
    "E07": ("convtx_asl_only", "Own Conv1D+Transformer, augmentation", "ASL Citizen only", ["--arch", "convtx", "--sources", "aslcitizen"]),
    "E08": ("convtx", "Own Conv1D+Transformer, augmentation", "ASL Citizen + WLASL", ["--arch", "convtx"]),
    "E09": ("convtx_noface", "E08 without face landmarks (faster in browser)", "ASL Citizen + WLASL", ["--arch", "convtx", "--drop-face"]),
    "E10": ("convtx_small", "E08 smaller: dim 128, 1 stage", "ASL Citizen + WLASL", ["--arch", "convtx", "--dim", "128", "--depth", "1"]),
    "E11": ("convtx_large", "E08 larger: dim 256, 3 stages", "ASL Citizen + WLASL", ["--arch", "convtx", "--dim", "256", "--depth", "3"]),
    "E12": ("convtx_ft", "E09 pretrained on 1,043 other signs, then fine-tuned", "+ pretraining set",
            ["--arch", "convtx", "--drop-face", "--init", str(RUNS / "pretrain_convtx" / "best.pt"), "--lr", "5e-4"]),
}
# The top candidates are trained again with other random seeds: the val/test differences between
# them are small, so we compare the mean (and spread) over 3 seeds before choosing.
SEEDS = {"E08": [1, 2], "E09": [1, 2], "E12": [1, 2]}
PRETRAIN = ["--index", str(ROOT / "data" / "pretrain_index.csv"), "--arch", "convtx", "--drop-face",
            "--epochs", "60", "--out", str(RUNS / "pretrain_convtx")]


def train(cmd, out):
    if (Path(out) / "report.json").exists():
        print(f"{out}: done already")
        return
    print(f"=== {out}: {' '.join(cmd)}", flush=True)
    subprocess.run([PY, str(ML_DIR / "scripts" / "train.py"), *cmd, "--out", str(out)], check=True)


def run(eid):
    folder, _, _, cmd = EXPERIMENTS[eid]
    if cmd is None:
        if not (RUNS / folder / "report.json").exists():
            subprocess.run([PY, str(ML_DIR / "scripts" / "baselines.py")], check=True)
        return
    if "--init" in cmd and not (RUNS / "pretrain_convtx" / "best.pt").exists():
        if not (ROOT / "data" / "pretrain_index.csv").exists():
            print(f"{eid}: skipped (no data/pretrain_index.csv, see README)")
            return
        train(PRETRAIN[:-2], RUNS / "pretrain_convtx")
    train(cmd, RUNS / folder)
    for seed in SEEDS.get(eid, []):
        train(cmd + ["--seed", str(seed)], RUNS / f"{folder}_s{seed}")


def seed_stats(folder):
    """test top-1 over seed 0 + extra seeds -> (mean, std, n)"""
    import numpy as np
    vals = []
    for f in [folder] + [f"{folder}_s{s}" for s in range(1, 10)]:
        p = RUNS / f / "report.json"
        if p.exists():
            r = json.loads(p.read_text())
            vals.append((r["val"]["top1"], r["tests"]["test"]["top1"], r["tests"]["test"]["macro_f1"]))
    if len(vals) < 2:
        return None
    v = np.array(vals)
    return {"n": len(v), "val_mean": float(v[:, 0].mean()), "test_mean": float(v[:, 1].mean()),
            "test_std": float(v[:, 1].std()), "f1_mean": float(v[:, 2].mean())}


def summary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    rows = []
    for eid, (folder, what, data, _) in EXPERIMENTS.items():
        p = RUNS / folder / "report.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        t = r["tests"].get("test") or {}
        tw = r["tests"].get("test_wlasl") or {}
        rows.append({"id": eid, "folder": folder, "approach": what, "data": data,
                     "params_M": round(r["params"] / 1e6, 2) if r.get("params") else None,
                     "val_top1": r["val"]["top1"], "test_top1": t.get("top1"), "test_top5": t.get("top5"),
                     "test_macro_f1": t.get("macro_f1"), "wlasl_top1": tw.get("top1"),
                     "cpu_ms": r.get("cpu_latency_ms"), "train_min": r.get("train_minutes"),
                     "seeds": seed_stats(folder)})
    if not rows:
        print("no finished runs")
        return
    deep = [r for r in rows if r["params_M"]]
    sel_key = lambda r: r["seeds"]["val_mean"] if r["seeds"] else r["val_top1"] - 1  # seed-averaged candidates first
    best = max(deep, key=sel_key) if deep else None
    f = lambda v, d=3: "–" if v is None else f"{v:.{d}f}"
    lines = ["| # | Approach | Training data | Params (M) | Val top-1 | **Test top-1** | Test top-5 | Test macro-F1 | Test top-1, 3 seeds | WLASL test top-1 | CPU ms/sign | Selected |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sel = "✔" if best and r["id"] == best["id"] else ""
        b = "**" if sel else ""
        lines.append(f"| {r['id']} | {b}{r['approach']}{b} | {r['data']} | {f(r['params_M'], 2)} | {f(r['val_top1'])} | "
                     f"{b}{f(r['test_top1'])}{b} | {f(r['test_top5'])} | {f(r['test_macro_f1'])} | "
                     f"{(f(r['seeds']['test_mean']) + ' ± ' + f(r['seeds']['test_std'])) if r['seeds'] else '–'} | {f(r['wlasl_top1'])} | "
                     f"{f(r['cpu_ms'], 1)} | {sel} |")
    table = "\n".join(lines)
    (res / "experiments.md").write_text(
        "# Experiment comparison\n\nSame test set for every row: ASL Citizen official **test signers** "
        "(people never seen in training). WLASL test = videos whose landmarks we extracted ourselves "
        "with the extension's MediaPipe models (46 clips, noisy). Final model chosen by **validation** top-1 "
        "averaged over 3 random seeds (single runs differ by about ±1 point).\n\n" + table + "\n",
        encoding="utf-8")
    with open(res / "experiments.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    print(table)

    # ---- figures
    names = [r["id"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(names, [r["test_top1"] or 0 for r in rows], color=["#2a78d6" if best and r["id"] == best["id"] else "#9bb8dd" for r in rows])
    ax.set_ylabel("Test top-1 accuracy"); ax.set_ylim(0, 1); ax.set_title("Experiments (same test signers)")
    for i, r in enumerate(rows):
        ax.text(i, (r["test_top1"] or 0) + 0.01, f(r["test_top1"], 2), ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(res / "experiments.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for r in deep:
        h = RUNS / r["folder"] / "history.json"
        if h.exists():
            hist = json.loads(h.read_text())
            ax.plot([e["val_top1"] for e in hist], label=f"{r['id']} {r['folder']}", lw=1.2)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation top-1"); ax.legend(fontsize=7); ax.set_title("Training curves")
    fig.tight_layout(); fig.savefig(res / "training_curves.png", dpi=150); plt.close(fig)

    if best:
        rep = json.loads((RUNS / best["folder"] / "report.json").read_text())
        t = rep["tests"]["test"]
        labels = rep["labels"]
        cm = np.array(t["confusion_matrix"], float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(11, 10))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Confusion matrix, {best['id']} on test signers (row-normalised)")
        fig.tight_layout(); fig.savefig(res / "confusion_matrix.png", dpi=150); plt.close(fig)
        pc = sorted(t["per_class"].items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar([k for k, _ in pc], [v for _, v in pc], color="#2a78d6")
        ax.set_xticks(range(len(pc)), [k for k, _ in pc], rotation=90, fontsize=7)
        ax.set_ylabel("test accuracy"); ax.set_ylim(0, 1); ax.set_title(f"Per-sign accuracy, {best['id']}")
        fig.tight_layout(); fig.savefig(res / "per_class.png", dpi=150); plt.close(fig)
        print(f"selected: {best['id']} {best['folder']} (best seed-averaged validation top-1)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252 (table has ✔ and ±)
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        for eid in ([a.only] if a.only else EXPERIMENTS):
            run(eid)
    summary()


if __name__ == "__main__":
    main()
