// Offscreen "engine" page. Runs both directions:
//   A) meeting tab audio -> Whisper (worker) -> captions for the deaf user
//   B) webcam -> MediaPipe -> sign model -> words -> sentence -> captions for everyone
import { MSG } from '../shared/config.js';
import { SignRecognizer } from '../shared/sign-recognizer.js';
import { SentenceBuilder } from '../shared/sentence-builder.js';

const toBackground = (m) => chrome.runtime.sendMessage({ target: 'background', ...m }).catch(() => {});
const status = (text, extra = {}) => toBackground({ type: MSG.STATUS, status: { text, ...extra } });
const caption = (kind, text, final) => toBackground({ type: MSG.CAPTION, kind, text, final });

// ------------------------------------------------------------------ resampler
class Resampler {
  constructor(inRate, outRate) { this.ratio = inRate / outRate; this.t = 0; this.pending = new Float32Array(0); }
  push(input) {
    const data = new Float32Array(this.pending.length + input.length);
    data.set(this.pending); data.set(input, this.pending.length);
    const out = new Float32Array(Math.max(0, Math.ceil((data.length - 1 - this.t) / this.ratio)));
    let t = this.t, n = 0;
    while (t + 1 < data.length && n < out.length) {
      const i = Math.floor(t), f = t - i;
      out[n++] = data[i] * (1 - f) + data[i + 1] * f;
      t += this.ratio;
    }
    const keep = Math.floor(t);
    this.pending = data.slice(keep);
    this.t = t - keep;
    return out.subarray(0, n);
  }
}

// ------------------------------------------------------------------ A) speech
class SpeechPipeline {
  async start(streamId, settings) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } },
      video: false,
    });
    this.ctx = new AudioContext();
    const src = this.ctx.createMediaStreamSource(this.stream);
    src.connect(this.ctx.destination); // tab capture mutes the tab - play it back so the meeting stays audible
    await this.ctx.audioWorklet.addModule(chrome.runtime.getURL('audio-processor.js'));
    const node = new AudioWorkletNode(this.ctx, 'pcm-capture');
    const silent = this.ctx.createGain();
    silent.gain.value = 0;
    src.connect(node).connect(silent).connect(this.ctx.destination);

    this.worker = new Worker(chrome.runtime.getURL('stt-worker.js'), { type: 'module' });
    this.worker.onmessage = ({ data }) => {
      if (data.type === 'status') status(data.text, { stt: data.text });
      if (data.type === 'partial') caption('speech', data.text, false);
      if (data.type === 'final') caption('speech', data.text, true);
      if (data.type === 'error') status(`Speech error: ${data.error}`);
    };
    this.worker.postMessage({ type: 'init', model: settings.sttModel, language: settings.sttLanguage });

    const rs = new Resampler(this.ctx.sampleRate, 16000);
    node.port.onmessage = ({ data }) => {
      const pcm = rs.push(data);
      if (pcm.length) this.worker.postMessage({ type: 'audio', samples: pcm.slice() });
    };
  }
  stop() {
    this.worker?.terminate();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.ctx?.close();
  }
}

// ------------------------------------------------------------------ B) sign
class SignPipeline {
  async start(settings) {
    this.running = true;
    this.words = [];
    this.lastWordAt = 0;
    this.sentences = new SentenceBuilder({ language: settings.sentenceLanguage });
    const mode = await this.sentences.init();
    status(`Sentence builder: ${mode}`, { sentence: mode });

    this.recognizer = new SignRecognizer({
      useFace: settings.useFace,
      onWord: ({ label }) => {
        this.words.push(label);
        this.lastWordAt = performance.now();
        caption('sign', `${this.words.join(' ')} …`, false);
      },
    });
    await this.recognizer.init((t) => status(t, { sign: t }));

    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    const track = this.stream.getVideoTracks()[0];
    const reader = new MediaStreamTrackProcessor({ track }).readable.getReader();
    const minGap = 1000 / (settings.signFps || 20);
    let last = 0;
    this.sentenceTimer = setInterval(() => this.maybeFinishSentence(), 250);
    status('Running', { running: true });

    // Read frames independently of rendering (offscreen pages are never visible).
    (async () => {
      while (this.running) {
        const { value: frame, done } = await reader.read();
        if (done) break;
        const now = performance.now();
        if (now - last < minGap) { frame.close(); continue; }
        last = now;
        try {
          const bmp = await createImageBitmap(frame);
          frame.close();
          await this.recognizer.processFrame(bmp, now);
          bmp.close();
        } catch (e) {
          try { frame.close(); } catch { /* already closed */ }
          console.error('[SignBridge] frame error', e);
        }
      }
      reader.releaseLock();
    })();
  }

  async maybeFinishSentence() {
    // A pause of 2 s without new signs ends the sentence.
    if (!this.words.length || this.recognizer.signing) return;
    if (performance.now() - this.lastWordAt < 2000) return;
    const glosses = this.words;
    this.words = [];
    const sentence = await this.sentences.build(glosses);
    caption('sign', sentence, true);
  }

  stop() {
    this.running = false;
    clearInterval(this.sentenceTimer);
    this.stream?.getTracks().forEach((t) => t.stop());
    this.recognizer?.close();
  }
}

// ------------------------------------------------------------------ control
let speech = null;
let sign = null;

async function startAll({ streamId, settings }) {
  await stopAll();
  const errors = [];
  if (settings.speech && streamId) {
    speech = new SpeechPipeline();
    try { await speech.start(streamId, settings); } catch (e) { errors.push(`speech: ${e.message}`); speech = null; }
  }
  if (settings.sign) {
    sign = new SignPipeline();
    try { await sign.start(settings); } catch (e) { errors.push(`sign: ${e.message}`); sign?.stop(); sign = null; }
  }
  if (!speech && !sign) throw new Error(errors.join(' | ') || 'nothing enabled');
  if (errors.length) status(`Partly running - ${errors.join(' | ')}`);
}

async function stopAll() {
  speech?.stop(); speech = null;
  sign?.stop(); sign = null;
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.target !== 'offscreen') return;
  const run = msg.type === MSG.OFFSCREEN_START ? startAll(msg) : stopAll();
  run.then(() => sendResponse({ ok: true }), (e) => sendResponse({ ok: false, error: String(e?.message || e) }));
  return true;
});
