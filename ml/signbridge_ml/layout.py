"""Landmark layout shared with the Chrome extension (shared/landmark_layout.json).

Every frame is stored as an array of shape (P, 3) = (num_points, xyz) with NaN
for anything MediaPipe did not detect.

Coordinate convention (IMPORTANT, same in Python and JS): MediaPipe returns x in
0..1 of the image WIDTH and y in 0..1 of the image HEIGHT. We multiply x (and z)
by width/height, so x and y are both "units of image height". Without this, a
16:9 dataset video and a 4:3 webcam would stretch hand shapes differently. The SAME layout and the SAME hand
assignment logic are implemented in extension/src/shared/landmarks.js.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LAYOUT_PATH = Path(__file__).resolve().parents[2] / "shared" / "landmark_layout.json"

# Offsets of each landmark type inside the 543-point MediaPipe Holistic layout
# (used by the Kaggle "Isolated Sign Language Recognition" / GISLR dataset).
HOLISTIC_OFFSETS = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}


class Layout:
    def __init__(self, path: Path = LAYOUT_PATH):
        cfg = json.loads(Path(path).read_text())
        self.cfg = cfg
        self.version = cfg["version"]
        self.num_frames = cfg["num_frames"]
        self.segmenter = cfg["segmenter"]
        self.groups = cfg["groups"]
        self.offsets: dict[str, int] = {}
        off = 0
        for g in self.groups:
            self.offsets[g["name"]] = off
            off += len(g["indices"])
        self.num_points = off

        # positions inside our layout
        self.left_hand = np.arange(self.offsets["left_hand"], self.offsets["left_hand"] + 21)
        self.right_hand = np.arange(self.offsets["right_hand"], self.offsets["right_hand"] + 21)
        self.face = np.arange(self.offsets["face"], self.offsets["face"] + len(self._group("face")["indices"]))
        self.left_shoulder = self.pos("pose", cfg["pose_left_shoulder"])
        self.right_shoulder = self.pos("pose", cfg["pose_right_shoulder"])
        self.flip_perm = self._build_flip_perm()

    def _group(self, name: str) -> dict:
        return next(g for g in self.groups if g["name"] == name)

    def pos(self, group: str, source_index: int) -> int:
        """Position in our layout of `source_index` from MediaPipe group `group`."""
        g = self._group(group)
        return self.offsets[group] + g["indices"].index(source_index)

    def _build_flip_perm(self) -> np.ndarray:
        """Permutation applied together with x -> 1-x for horizontal mirroring."""
        perm = np.arange(self.num_points)
        # swap hands
        perm[self.left_hand] = self.right_hand
        perm[self.right_hand] = self.left_hand
        for group, key in (("pose", "pose_mirror_pairs"), ("face", "face_mirror_pairs")):
            idx = self._group(group)["indices"]
            for a, b in self.cfg[key]:
                if a in idx and b in idx:
                    pa, pb = self.pos(group, a), self.pos(group, b)
                    perm[pa], perm[pb] = pb, pa
        return perm

    # ------------------------------------------------------------------ frames
    def empty_frame(self) -> np.ndarray:
        return np.full((self.num_points, 3), np.nan, dtype=np.float32)

    def assemble_frame(self, hands, handed_labels, pose, face, aspect: float = 1.0) -> np.ndarray:
        """Build one (P,3) frame from MediaPipe Tasks results.

        hands: list of hands, each a list of 21 (x, y, z)
        handed_labels: list of "Left"/"Right" (MediaPipe labels) per hand
        pose: list of 33 (x, y, z) or None
        face: list of 468/478 (x, y, z) or None
        aspect: image width / height (x and z are multiplied by it, see module docstring)
        """
        frame = self.empty_frame()
        left, right = assign_hands(hands, handed_labels, pose, self.cfg)
        sources = {"left_hand": left, "right_hand": right, "pose": pose, "face": face}
        for g in self.groups:
            src = sources[g["name"]]
            if src is None:
                continue
            off = self.offsets[g["name"]]
            for j, k in enumerate(g["indices"]):
                if k < len(src):
                    frame[off + j] = src[k][:3]
        frame[:, 0] *= aspect
        frame[:, 2] *= aspect
        return frame

    def from_holistic543(self, arr: np.ndarray) -> np.ndarray:
        """Convert (T, 543, 3) MediaPipe Holistic arrays (GISLR) to our layout (T, P, 3)."""
        idx = []
        for g in self.groups:
            base = HOLISTIC_OFFSETS[g["name"]]
            idx.extend(base + k for k in g["indices"])
        return arr[:, np.array(idx)].astype(np.float32)

    def hand_present(self, seq: np.ndarray) -> np.ndarray:
        """(T,) bool: at least one hand detected in the frame."""
        lw = ~np.isnan(seq[:, self.left_hand[0], 0])
        rw = ~np.isnan(seq[:, self.right_hand[0], 0])
        return lw | rw


def _dist(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def assign_hands(hands, handed_labels, pose, cfg):
    """Decide which detected hand is the signer's LEFT and which is RIGHT.

    We match hand wrists to the pose wrists (anatomical left/right, like
    MediaPipe Holistic / GISLR). If there is no pose, we fall back to the
    hand landmarker's label. MediaPipe assumes a mirrored (selfie) image; our
    frames are NOT mirrored, so the label is swapped.
    """
    left = right = None
    hands = list(hands or [])
    if not hands:
        return None, None
    if pose is not None and len(pose) > max(cfg["pose_left_wrist"], cfg["pose_right_wrist"]):
        lw, rw = pose[cfg["pose_left_wrist"]], pose[cfg["pose_right_wrist"]]
        if len(hands) == 1:
            w = hands[0][0]
            if _dist(w, lw) <= _dist(w, rw):
                left = hands[0]
            else:
                right = hands[0]
        else:
            a, b = hands[0], hands[1]
            c1 = _dist(a[0], lw) + _dist(b[0], rw)
            c2 = _dist(a[0], rw) + _dist(b[0], lw)
            left, right = (a, b) if c1 <= c2 else (b, a)
        return left, right
    for h, lab in zip(hands, handed_labels):
        if lab == "Left":
            right = right if right is not None else h
        else:
            left = left if left is not None else h
    return left, right
