"""Test the exported ONNX model live on your webcam, with the SAME segmenter as the extension.

  python scripts/live_demo.py
  python scripts/live_demo.py --model ../extension/public/models/sign

Sign one word, drop your hands, the prediction appears. Use this to tune the
segmenter values in shared/landmark_layout.json before touching the extension.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from _path import EXT_PUBLIC
from signbridge_ml.extractor import LandmarkExtractor
from signbridge_ml.layout import Layout
from signbridge_ml.sequence import Segmenter, resample


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(EXT_PUBLIC / "models" / "sign"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-face", action="store_true")
    a = ap.parse_args()
    mdir = Path(a.model)
    cfg = json.loads((mdir / "sign_config.json").read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(mdir / "model.onnx"), providers=["CPUExecutionProvider"])
    layout = Layout()
    use_face = cfg.get("use_face", True) and not a.no_face
    ex = LandmarkExtractor(layout, use_face=use_face)
    print(f"model: {len(cfg['labels'])} labels, face landmarks {'on' if use_face else 'off'}; sign, then drop your hands")
    seg = Segmenter(layout)
    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    words, last_word_t, sentence = [], 0.0, ""
    t_start = time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ts = (time.time() - t_start) * 1000
        frame = ex.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts)
        h, w = bgr.shape[:2]
        for p in frame:
            if not np.isnan(p[0]):
                cv2.circle(bgr, (int(p[0] * w), int(p[1] * h)), 2, (0, 255, 0), -1)
        done = seg.push(frame, ts)
        if done is not None:
            x = resample(done, cfg["num_frames"])[None]
            prob = softmax(sess.run(None, {"landmarks": x})[0][0])
            top = prob.argsort()[::-1][:3]
            label, conf = cfg["labels"][top[0]], float(prob[top[0]])
            print(" | ".join(f"{cfg['labels'][i]} {prob[i]:.2f}" for i in top), f"({len(done)} frames)")
            if conf >= cfg["confidence_threshold"] and label != cfg["none_label"]:
                words.append(label)
                last_word_t = time.time()
        if words and time.time() - last_word_t > 2.0:
            sentence = " ".join(words)
            words = []
        view = cv2.flip(bgr, 1)
        state = "SIGNING" if seg.state == "active" else "waiting for hands"
        cv2.putText(view, state, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.putText(view, " ".join(words), (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(view, sentence, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("live demo (q to quit)", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    ex.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
