"""Export a trained checkpoint to ONNX for the Chrome extension.

  python scripts/export_onnx.py --ckpt runs/convtx/best.pt

Writes extension/public/models/sign/model.onnx and sign_config.json,
then checks ONNX Runtime gives the same answer as PyTorch.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from _path import EXT_PUBLIC, ROOT
from signbridge_ml.layout import Layout
from signbridge_ml.model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "convtx" / "best.pt"))
    ap.add_argument("--out", default=str(EXT_PUBLIC / "models" / "sign"))
    ap.add_argument("--threshold", type=float, default=0.55, help="min confidence to accept a sign")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    layout = Layout()
    if ck["layout_version"] != layout.version:
        raise SystemExit("landmark_layout.json changed since training - retrain first")
    labels = ck["labels"]
    model = build_model(ck["arch"], layout, len(labels), **ck["model_kw"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T, P = layout.num_frames, layout.num_points
    dummy = torch.rand(1, T, P, 3)
    dummy[0, :, torch.as_tensor(layout.right_hand)] = float("nan")  # make sure NaN handling is traced
    kwargs = dict(input_names=["landmarks"], output_names=["logits"],
                  dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(model, (dummy,), str(out / "model.onnx"), dynamo=False, **kwargs)
    except TypeError:  # older torch without the `dynamo` argument
        torch.onnx.export(model, (dummy,), str(out / "model.onnx"), **kwargs)

    cfg = {
        "labels": labels,
        "num_frames": T,
        "num_points": P,
        "layout_version": layout.version,
        "confidence_threshold": a.threshold,
        "none_label": "_none",
        "arch": ck["arch"],
        "val_acc": ck.get("val_acc"),
        # the extension skips the face landmarker when the model was trained without face points
        "use_face": ck.get("use_face", True),
        "coords": "x and z multiplied by image width/height (units of image height)",
    }
    (out / "sign_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    for trial in range(3):
        x = torch.rand(1, T, P, 3)
        if trial == 1:
            x[0, :, torch.as_tensor(layout.left_hand)] = float("nan")
        if trial == 2:
            x[0, :10] = float("nan")
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run(None, {"landmarks": x.numpy()})[0]
        diff = float(np.abs(ref - got).max())
        print(f"check {trial}: max |torch - onnx| = {diff:.2e}")
        assert diff < 1e-3, "ONNX output differs from PyTorch"
    import time
    x = np.random.rand(1, T, P, 3).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"landmarks": x})
    t0 = time.perf_counter()
    for _ in range(50):
        sess.run(None, {"landmarks": x})
    ms = (time.perf_counter() - t0) / 50 * 1000
    size = (out / "model.onnx").stat().st_size / 1e6
    print(f"exported {out / 'model.onnx'} ({size:.1f} MB), {len(labels)} labels, "
          f"ONNX Runtime CPU {ms:.1f} ms per sign, use_face={cfg['use_face']}")


if __name__ == "__main__":
    main()
