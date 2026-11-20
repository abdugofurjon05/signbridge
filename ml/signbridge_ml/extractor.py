"""MediaPipe Tasks landmark extraction (same .task models as the extension)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .layout import Layout

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "assets" / "mediapipe"


class LandmarkExtractor:
    """Runs hand + pose (+ face) landmarkers on RGB frames and returns (P,3) frames.

    Use one extractor per video (timestamps must increase monotonically).
    """

    def __init__(self, layout: Layout, model_dir: Path = DEFAULT_MODEL_DIR, use_face: bool = True):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.layout = layout
        self.use_face = use_face
        model_dir = Path(model_dir)
        for f in ("hand_landmarker.task", "pose_landmarker_lite.task", "face_landmarker.task"):
            if not (model_dir / f).exists():
                raise FileNotFoundError(
                    f"{model_dir / f} missing. Run: python scripts/download_assets.py"
                )

        def base(name):
            return mp_python.BaseOptions(model_asset_path=str(model_dir / name))

        mode = vision.RunningMode.VIDEO
        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=base("hand_landmarker.task"),
                running_mode=mode,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=base("pose_landmarker_lite.task"), running_mode=mode)
        )
        self.face = None
        if use_face:
            self.face = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=base("face_landmarker.task"), running_mode=mode, num_faces=1
                )
            )
        self._last_ts = -1

    def process(self, rgb: np.ndarray, ts_ms: int) -> np.ndarray:
        ts_ms = int(ts_ms)
        if ts_ms <= self._last_ts:
            ts_ms = self._last_ts + 1
        self._last_ts = ts_ms
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        hr = self.hand.detect_for_video(image, ts_ms)
        hands = [[(p.x, p.y, p.z) for p in h] for h in hr.hand_landmarks]
        labels = [c[0].category_name if c else "" for c in hr.handedness]

        pr = self.pose.detect_for_video(image, ts_ms)
        pose = [(p.x, p.y, p.z) for p in pr.pose_landmarks[0]] if pr.pose_landmarks else None

        face = None
        if self.face is not None:
            fr = self.face.detect_for_video(image, ts_ms)
            face = [(p.x, p.y, p.z) for p in fr.face_landmarks[0]] if fr.face_landmarks else None

        h, w = rgb.shape[:2]
        return self.layout.assemble_frame(hands, labels, pose, face, aspect=w / h)

    def close(self):
        for m in (self.hand, self.pose, self.face):
            if m is not None:
                m.close()


def extract_video(path: str, layout: Layout, model_dir: Path = DEFAULT_MODEL_DIR,
                  start_frame: int | None = None, end_frame: int | None = None,
                  use_face: bool = True) -> np.ndarray:
    """Extract a whole video file -> (T, P, 3) float32 array."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ex = LandmarkExtractor(layout, model_dir, use_face=use_face)
    frames = []
    i = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if start_frame is not None and i < start_frame:
                i += 1
                continue
            if end_frame is not None and i > end_frame:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(ex.process(rgb, int(i * 1000 / fps)))
            i += 1
    finally:
        cap.release()
        ex.close()
    if not frames:
        return np.zeros((0, layout.num_points, 3), np.float32)
    return np.stack(frames).astype(np.float32)
