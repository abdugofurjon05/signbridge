// JS twin of ml/signbridge_ml/sequence.py (trim_to_hands, resample, Segmenter). Keep in sync!
import { LAYOUT, NUM_POINTS, handPresent } from './landmarks.js';

export function trimToHands(frames, pad = 2) {
  let first = -1, last = -1;
  frames.forEach((f, i) => { if (handPresent(f)) { if (first < 0) first = i; last = i; } });
  if (first < 0) return frames;
  return frames.slice(Math.max(0, first - pad), Math.min(frames.length, last + pad + 1));
}

/** frames: Float32Array[] (each NUM_POINTS*3) -> Float32Array(T*NUM_POINTS*3) */
export function resample(frames, T) {
  const K = NUM_POINTS * 3;
  const out = new Float32Array(T * K).fill(NaN);
  const n = frames.length;
  if (n === 0) return out;
  for (let t = 0; t < T; t++) {
    const pos = n === 1 ? 0 : (t * (n - 1)) / (T - 1);
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, n - 1);
    const w = pos - i0;
    const near = w < 0.5 ? i0 : i1;
    const a = frames[i0], b = frames[i1], c = frames[near];
    const o = t * K;
    for (let k = 0; k < K; k++) {
      const va = a[k], vb = b[k];
      out[o + k] = Number.isNaN(va) || Number.isNaN(vb) ? c[k] : va + (vb - va) * w;
    }
  }
  return out;
}

/** Cuts the live landmark stream into one-sign segments (hands up -> sign -> hands down). */
export class Segmenter {
  constructor(overrides = {}) {
    this.cfg = { ...LAYOUT.segmenter, ...overrides };
    this.reset();
  }
  reset() {
    this.state = 'idle';
    this.pre = [];
    this.run = 0;
    this.buf = [];
    this.startTs = 0;
    this.lastHandTs = 0;
  }
  _finish() {
    const seg = this.buf;
    const dur = this.lastHandTs - this.startTs;
    this.reset();
    if (!seg.length) return null;
    const trimmed = trimToHands(seg, this.cfg.trim_pad);
    if (trimmed.length < this.cfg.min_frames || dur < this.cfg.min_ms) return null;
    return trimmed;
  }
  /** returns an array of frames when a sign has ended, else null */
  push(frame, tsMs) {
    const present = handPresent(frame);
    if (this.state === 'idle') {
      this.pre.push(frame);
      if (this.pre.length > this.cfg.pre_roll + 1) this.pre.shift();
      this.run = present ? this.run + 1 : 0;
      if (this.run >= this.cfg.start_frames) {
        this.state = 'active';
        this.buf = [...this.pre];
        this.startTs = tsMs;
        this.lastHandTs = tsMs;
      }
      return null;
    }
    this.buf.push(frame);
    if (present) this.lastHandTs = tsMs;
    if (tsMs - this.lastHandTs >= this.cfg.end_gap_ms) return this._finish();
    if (tsMs - this.startTs >= this.cfg.max_ms) return this._finish();
    return null;
  }
}
