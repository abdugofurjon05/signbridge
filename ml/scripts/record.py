"""Record your own training clips from the webcam.

  python scripts/record.py --signer ali --labels vocab.txt --reps 25

Controls (in the video window):
  SPACE  record one clip of the current sign (short countdown, then records)
  N / P  next / previous sign
  D      delete the last clip you recorded (bad take)
  Q      quit

Clips are saved as data/videos/<signer>/<label>/<label>_<signer>_<time>.mp4
Then run scripts/extract_videos.py to turn them into landmark files.

Recording tips: start with hands DOWN (out of frame or at the waist), sign once,
drop the hands again. This is exactly how the live segmenter cuts signs, so
training clips and live clips look the same. Record `_none` too: scratching,
waving, touching hair, adjusting glasses - movements that are NOT signs.
"""
import argparse
import time
from pathlib import Path

import cv2

from _path import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="short id of the person signing, e.g. ali")
    ap.add_argument("--labels", required=True, help="text file, one sign label per line")
    ap.add_argument("--reps", type=int, default=25, help="target clips per sign")
    ap.add_argument("--seconds", type=float, default=2.5, help="clip length")
    ap.add_argument("--out", default=str(ROOT / "data" / "videos"))
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()

    labels = [l.strip() for l in Path(a.labels).read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("#")]
    out = Path(a.out) / a.signer
    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    li, last_clip = 0, None

    def count(label):
        d = out / label
        return len(list(d.glob("*.mp4"))) if d.exists() else 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed")
            break
        label = labels[li]
        view = cv2.flip(frame, 1)  # mirror ONLY for display; files are saved unmirrored
        n = count(label)
        color = (0, 200, 0) if n >= a.reps else (0, 200, 255)
        cv2.putText(view, f"{label}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
        cv2.putText(view, f"{n}/{a.reps}   [{li + 1}/{len(labels)}]  SPACE=rec N/P=next/prev D=del Q=quit",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("record", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("n"):
            li = (li + 1) % len(labels)
        if k == ord("p"):
            li = (li - 1) % len(labels)
        if k == ord("d") and last_clip and last_clip.exists():
            last_clip.unlink()
            print(f"deleted {last_clip}")
            last_clip = None
        if k == ord(" "):
            # countdown
            t0 = time.time()
            while time.time() - t0 < 1.0:
                ok, frame = cap.read()
                view = cv2.flip(frame, 1)
                cv2.putText(view, "get ready...", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.imshow("record", view)
                cv2.waitKey(1)
            d = out / label
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{label}_{a.signer}_{int(time.time() * 1000)}.mp4"
            h, w = frame.shape[:2]
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            t0 = time.time()
            while time.time() - t0 < a.seconds:
                ok, frame = cap.read()
                if not ok:
                    break
                vw.write(frame)
                view = cv2.flip(frame, 1)
                cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
                cv2.putText(view, f"REC {label}", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                cv2.imshow("record", view)
                cv2.waitKey(1)
            vw.release()
            last_clip = path
            print(f"saved {path}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
