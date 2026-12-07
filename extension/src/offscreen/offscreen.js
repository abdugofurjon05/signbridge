// Offscreen "engine" page. Runs both directions:
//   A) meeting tab audio -> Whisper (worker) -> captions for the deaf user
//   B) webcam -> MediaPipe -> sign model -> words -> sentence -> captions for everyone
import { MSG } from '../shared/config.js';
import { SignRecognizer } from '../shared/sign-recognizer.js';
import { SentenceBuilder } from '../shared/sentence-builder.js';
import { formatSlot } from '../shared/candidates.js';

const toBackground = (m) => chrome.runtime.sendMessage({ target: 'background', ...m }).catch(() => {});
const status = (text, extra = {}) => toBackground({ type: MSG.STATUS, status: { text, ...extra } });
const caption = (kind, text, final, extra = {}) => toBackground({ type: MSG.CAPTION, kind, text, final, ...extra });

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
    this.sentences = new SentenceBuilder({ language: settings.sentenceLanguage, useLLM: !!settings.useLLM, myName: settings.myName });
    const mode = await this.sentences.init();
    status(`Sentence builder: ${mode}`, { sentence: mode });

    this.recognizer = new SignRecognizer({
      useFace: settings.useFace,
      delegate: settings.mpDelegate || 'GPU',
      onWord: ({ slot }) => {
        this.words.push(slot);   // may hold 2-3 guesses: shown as GOOD/THANK-YOU? until the sentence decides
        this.lastWordAt = performance.now();
        caption('sign', `${this.words.map(formatSlot).join(' ')} …`, false);
      },
      // a sign was cut out but rejected: tell ONLY the deaf user (overlay), so they can sign it again
      onPrediction: (p) => {
        if (p.slot) return; // accepted
        const guess = p.top.find((t) => t.label !== this.recognizer.cfg.none_label);
        caption('hint', guess && guess.p > 0.15 ? `not sure (${guess.label}?), please sign again` : 'not recognised, please sign again', false);
      },
    });
    await this.recognizer.init((t) => status(t, { sign: t }));

    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    const track = this.stream.getVideoTracks()[0];
    // maxBufferSize 1: if a frame takes long, older frames are dropped, so we never fall behind the camera
    const reader = new MediaStreamTrackProcessor({ track, maxBufferSize: 1 }).readable.getReader();
    // optional cap on the processing rate. Compared with a tolerance on the CAMERA timestamps:
    // a strict "now - last < 1000/fps" check silently threw away every 2nd frame of a 30 fps camera.
    const minGap = 1000 / 30 - 8; // at most ~30 fps (a stored old "signFps" setting is ignored on purpose)
    let lastTs = -Infinity;
    let wasSigning = false;
    this.directFrames = settings.directFrames !== false;
    this.sentenceTimer = setInterval(() => this.maybeFinishSentence(), 250);
    status('Running', { running: true });

    // ---- speed statistics (every 2 s): processed fps, ms per frame, how old frames are when processed
    const st = { n: 0, ms: 0, lag: 0, t0: performance.now(), base: Infinity };
    this.statsTimer = setInterval(() => {
      const dt = (performance.now() - st.t0) / 1000;
      const s = { fps: +(st.n / dt).toFixed(1), msPerFrame: st.n ? Math.round(st.ms / st.n) : 0,
        lagMs: st.n ? Math.round(st.lag / st.n) : 0, devices: this.recognizer.devices };
      chrome.runtime.sendMessage({ target: 'stats', type: 'SIGN_STATS', stats: s }).catch(() => {});
      status(`Running · signs ${s.fps} fps, ${s.msPerFrame} ms/frame, lag ${s.lagMs} ms`, { signStats: s });
      Object.assign(st, { n: 0, ms: 0, lag: 0, t0: performance.now() });
    }, 2000);

    // Read frames independently of rendering (offscreen pages are never visible).
    (async () => {
      while (this.running) {
        const { value: frame, done } = await reader.read();
        if (done) break;
        const now = performance.now();
        const ts = frame.timestamp / 1000;
        if (ts - lastTs < minGap) { frame.close(); continue; }
        lastTs = ts;
        // frame age: capture timestamp (µs) vs now, relative to the smallest offset seen
        const off = now - frame.timestamp / 1000;
        st.base = Math.min(st.base, off);
        try {
          if (this.directFrames) {
            // MediaPipe reads the VideoFrame directly (no extra copy); falls back to a bitmap copy if unsupported
            try { await this.recognizer.processFrame(frame, now); } catch (e) {
              console.warn('[SignBridge] VideoFrame input failed, using ImageBitmap', e);
              this.directFrames = false;
            } finally { frame.close(); }
          } else {
            const bmp = await createImageBitmap(frame);
            frame.close();
            await this.recognizer.processFrame(bmp, now);
            bmp.close();
          }
          st.n++; st.ms += performance.now() - now; st.lag += off - st.base;
          if (this.recognizer.signing !== wasSigning) {   // show "signing…" to the deaf user
            wasSigning = this.recognizer.signing;
            caption('state', wasSigning ? 'signing' : 'idle', false);
          }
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
    const slots = this.words;
    this.words = [];
    const { text, glosses, unsure } = await this.sentences.build(slots);
    // signs the sentence could not decide: only the deaf user sees this hint, so they can sign it again.
    // Sent in the same message: a separate one could arrive first and be cleared by the caption.
    const hint = unsure.length ? `not sure: ${unsure.map((a) => a.join(' or ')).join(', ')}. Sign again if it is wrong` : '';
    caption('sign', text, true, { hint, glosses: glosses.join(' ') }); // glosses: shown to the deaf user only
  }

  stop() {
    this.running = false;
    clearInterval(this.sentenceTimer);
    clearInterval(this.statsTimer);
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
