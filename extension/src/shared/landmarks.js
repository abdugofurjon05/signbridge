// JS twin of ml/signbridge_ml/layout.py. Keep the two in sync!
import layout from '../../../shared/landmark_layout.json';

export const LAYOUT = layout;
export const OFFSETS = {};
let off = 0;
for (const g of layout.groups) { OFFSETS[g.name] = off; off += g.indices.length; }
export const NUM_POINTS = off;
export const NUM_FRAMES = layout.num_frames;
export const LEFT_WRIST = OFFSETS.left_hand;   // position of left-hand landmark 0
export const RIGHT_WRIST = OFFSETS.right_hand;

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** Same logic as assign_hands() in layout.py. */
export function assignHands(hands, handedness, pose) {
  let left = null, right = null;
  if (!hands || hands.length === 0) return { left, right };
  const lwI = layout.pose_left_wrist, rwI = layout.pose_right_wrist;
  if (pose && pose.length > Math.max(lwI, rwI)) {
    const lw = pose[lwI], rw = pose[rwI];
    if (hands.length === 1) {
      const w = hands[0][0];
      if (dist(w, lw) <= dist(w, rw)) left = hands[0]; else right = hands[0];
    } else {
      const [a, b] = hands;
      const c1 = dist(a[0], lw) + dist(b[0], rw);
      const c2 = dist(a[0], rw) + dist(b[0], lw);
      [left, right] = c1 <= c2 ? [a, b] : [b, a];
    }
    return { left, right };
  }
  // No pose: MediaPipe assumes mirrored input, our frames are not mirrored -> swap label.
  hands.forEach((h, i) => {
    const label = handedness?.[i]?.[0]?.categoryName;
    if (label === 'Left') { if (!right) right = h; } else if (!left) left = h;
  });
  return { left, right };
}

/**
 * Build one frame: Float32Array(NUM_POINTS * 3), NaN where missing.
 * aspect = image width / height. x and z are multiplied by it so x and y are both in
 * "units of image height" (same convention as layout.py; the model was trained this way).
 */
export function assembleFrame({ hands, handedness, pose, face }, aspect = 1) {
  const frame = new Float32Array(NUM_POINTS * 3).fill(NaN);
  const { left, right } = assignHands(hands, handedness, pose);
  const sources = { left_hand: left, right_hand: right, pose, face };
  for (const g of layout.groups) {
    const src = sources[g.name];
    if (!src) continue;
    const base = OFFSETS[g.name];
    g.indices.forEach((k, j) => {
      const p = src[k];
      if (!p) return;
      const o = (base + j) * 3;
      frame[o] = p.x * aspect; frame[o + 1] = p.y; frame[o + 2] = (p.z ?? 0) * aspect;
    });
  }
  return frame;
}

export function handPresent(frame) {
  return !Number.isNaN(frame[LEFT_WRIST * 3]) || !Number.isNaN(frame[RIGHT_WRIST * 3]);
}
