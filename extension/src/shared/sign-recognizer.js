// Webcam frame -> MediaPipe landmarks -> segmenter -> our ONNX sign model -> word.
import { FilesetResolver, HandLandmarker, PoseLandmarker, FaceLandmarker } from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web';
import { assembleFrame, NUM_POINTS } from './landmarks.js';
import { Segmenter, resample } from './segmenter.js';
import { toSlot } from './candidates.js';

const url = (p) => chrome.runtime.getURL(p);

const delegates = {}; // which device each MediaPipe model really uses (shown in the stats)
let preferred = 'GPU'; // set per recognizer (see constructor)
async function createWithFallback(Cls, vision, options, name) {
  if (preferred === 'CPU') {
    delegates[name] = 'CPU';
    return Cls.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'CPU' } });
  }
  try {
    const m = await Cls.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'GPU' } });
    delegates[name] = 'GPU';
    return m;
  } catch (e) {
    console.warn(`[SignBridge] ${name} landmarker GPU failed, using CPU`, e);
    delegates[name] = 'CPU';
    return Cls.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'CPU' } });
  }
}

export class SignRecognizer {
  /**
   * @param {object} o
   * @param {(w:{label:string, confidence:number, top:Array, slot:object}) => void} o.onWord  accepted sign;
   *        slot = {label, p, alts}: alts has 2-3 signs when the model hesitated (see candidates.js)
   * @param {(p:{label:string, confidence:number, top:Array, slot:object|null}) => void} [o.onPrediction]
   *        every segment (slot null = rejected)
   * @param {boolean} [o.useFace]
   */
  constructor({ onWord, onPrediction, useFace = true, delegate = 'GPU' }) {
    this.delegate = delegate;
    this.onWord = onWord;
    this.onPrediction = onPrediction;
    this.useFace = useFace;
    this.segmenter = new Segmenter();
    this.lastTs = 0;
    this.lastLandmarks = null; // for drawing in the setup/test page
  }

  async init(onStatus = () => {}) {
    // 1) our sign model + its config first: it decides whether face landmarks are needed
    onStatus('Loading sign model...');
    const res = await fetch(url('models/sign/sign_config.json'));
    if (!res.ok) throw new Error('Sign model missing: run ml/scripts/export_onnx.py, then rebuild the extension.');
    this.cfg = await res.json();
    if (this.cfg.num_points !== NUM_POINTS) throw new Error('Sign model was trained with a different landmark layout.');
    if (this.cfg.use_face === false) this.useFace = false; // model never saw face points: skip the slowest landmarker
    ort.env.wasm.wasmPaths = url('ort/');
    ort.env.wasm.numThreads = self.crossOriginIsolated ? 2 : 1;
    this.session = await ort.InferenceSession.create(url('models/sign/model.onnx'), { executionProviders: ['wasm'] });

    // 2) MediaPipe landmark models (same .task files as the Python training pipeline)
    onStatus('Loading MediaPipe...');
    preferred = this.delegate;
    const vision = await FilesetResolver.forVisionTasks(url('mediapipe/wasm'));
    const common = { runningMode: 'VIDEO' };
    this.hand = await createWithFallback(HandLandmarker, vision, {
      ...common, numHands: 2,
      baseOptions: { modelAssetPath: url('mediapipe/models/hand_landmarker.task') },
    }, 'hand');
    this.pose = await createWithFallback(PoseLandmarker, vision, {
      ...common, baseOptions: { modelAssetPath: url('mediapipe/models/pose_landmarker_lite.task') },
    }, 'pose');
    if (this.useFace) {
      this.face = await createWithFallback(FaceLandmarker, vision, {
        ...common, numFaces: 1, baseOptions: { modelAssetPath: url('mediapipe/models/face_landmarker.task') },
      }, 'face');
    }
    onStatus('Sign recognition ready');
  }

  /** source: ImageBitmap | HTMLVideoElement | HTMLCanvasElement */
  async processFrame(source, tsMs = performance.now()) {
    if (tsMs <= this.lastTs) tsMs = this.lastTs + 1; // MediaPipe needs increasing timestamps
    this.lastTs = tsMs;
    const hr = this.hand.detectForVideo(source, tsMs);
    const pr = this.pose.detectForVideo(source, tsMs);
    const fr = this.face ? this.face.detectForVideo(source, tsMs) : null;
    const lm = {
      hands: hr.landmarks || [],
      handedness: hr.handedness || hr.handednesses || [],
      pose: pr.landmarks?.[0] || null,
      face: fr?.faceLandmarks?.[0] || null,
    };
    this.lastLandmarks = lm;
    const w = source.videoWidth || source.displayWidth || source.width;
    const h = source.videoHeight || source.displayHeight || source.height;
    const segment = this.segmenter.push(assembleFrame(lm, w && h ? w / h : 4 / 3), tsMs);
    if (segment) await this.classify(segment);
    return lm;
  }

  get signing() { return this.segmenter.state === 'active'; }

  /** e.g. "hand GPU, pose GPU" */
  get devices() { return Object.entries(delegates).map(([k, v]) => `${k} ${v}`).join(', '); }

  /** Classify a sign that is still in progress (e.g. a video file ended while the hands were up). */
  async flush() {
    if (this.segmenter.state !== 'active') return;
    const segment = this.segmenter._finish();
    if (segment) await this.classify(segment);
  }

  reset() { this.segmenter.reset(); }

  async classify(frames) {
    const T = this.cfg.num_frames;
    const data = resample(frames, T);
    const input = new ort.Tensor('float32', data, [1, T, NUM_POINTS, 3]);
    const out = await this.session.run({ landmarks: input });
    const logits = out.logits.data;
    let max = -Infinity;
    for (const v of logits) max = Math.max(max, v);
    const exps = Array.from(logits, (v) => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);
    const top = probs.map((p, i) => ({ label: this.cfg.labels[i], p }))
      .sort((a, b) => b.p - a.p).slice(0, 5);
    const noneP = probs[this.cfg.labels.indexOf(this.cfg.none_label)] ?? 0;
    const slot = toSlot(top, { threshold: this.cfg.confidence_threshold, noneLabel: this.cfg.none_label, noneP });
    const best = { label: top[0].label, confidence: top[0].p, top, slot, frames: frames.length };
    this.onPrediction?.(best);
    if (slot) this.onWord?.(best);
  }

  close() {
    this.hand?.close(); this.pose?.close(); this.face?.close();
    this.session?.release?.();
  }
}
