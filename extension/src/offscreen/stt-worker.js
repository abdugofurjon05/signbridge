// Speech-to-text worker: 16 kHz PCM in -> Whisper (Transformers.js, on-device) -> text out.
// Simple energy VAD cuts the audio into utterances; partial results are sent while someone talks.
import { pipeline, env } from '@huggingface/transformers';

// Everything is loaded from inside the extension - no network, no server.
const base = new URL('/', self.location.href).href;
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = `${base}models/`;
env.useBrowserCache = false; // Cache API does not support chrome-extension:// URLs
env.backends.onnx.wasm.wasmPaths = `${base}ort-tjs/`;

const SR = 16000;
const FRAME = 320; // 20 ms
const CFG = {
  startSpeechMs: 100,  // this much speech starts an utterance
  endSilenceMs: 700,   // this much silence ends it
  maxUtteranceS: 12,   // force a cut for long monologues
  partialEveryMs: 1200,
  prerollMs: 300,
  minRms: 0.008,
};
// Whisper "hallucinates" these on noise/silence
const JUNK = new Set(['', 'you', 'thank you.', 'thanks for watching!', 'thank you for watching.', '.', '...']);

let asr = null;
let language = null;
let multilingual = true;
let busy = false;
const finals = [];
let wantPartial = false;

let noise = 0.003;
let speaking = false;
let speechRun = 0;
let silence = 0;
let utter = [];
let utterLen = 0;
let preroll = [];
let carry = new Float32Array(0);
let lastPartial = 0;

const post = (m) => self.postMessage(m);

async function init({ model, language: lang }) {
  multilingual = !model.endsWith('.en');
  language = multilingual && lang && lang !== 'auto' ? lang : null;
  const hasGpu = !!(self.navigator.gpu && (await self.navigator.gpu.requestAdapter().catch(() => null)));
  const tries = hasGpu
    ? [['webgpu', { encoder_model: 'fp32', decoder_model_merged: 'q4' }], ['wasm', 'q8']]
    : [['wasm', 'q8']];
  for (const [device, dtype] of tries) {
    try {
      post({ type: 'status', text: `Loading speech model (${device})...` });
      asr = await pipeline('automatic-speech-recognition', model, { device, dtype });
      // warm-up so the first real caption is fast
      await asr(new Float32Array(SR), language ? { language, task: 'transcribe' } : {});
      post({ type: 'status', text: `Speech captions ready (${device})` });
      return;
    } catch (e) {
      console.warn(`[stt] ${device} failed`, e);
    }
  }
  post({ type: 'error', error: 'could not load the speech model (see console)' });
}

function concat(chunks, len) {
  const out = new Float32Array(len);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function transcribe(audio) {
  const out = await asr(audio, language ? { language, task: 'transcribe' } : {});
  const text = (out?.text || '').trim();
  return JUNK.has(text.toLowerCase()) ? '' : text;
}

async function runJobs() {
  if (busy || !asr) return;
  busy = true;
  try {
    while (finals.length) {
      const text = await transcribe(finals.shift());
      if (text) post({ type: 'final', text });
    }
    if (wantPartial && speaking && utterLen > SR * 0.8) {
      wantPartial = false;
      const text = await transcribe(concat(utter, utterLen));
      if (text && speaking) post({ type: 'partial', text });
    }
  } catch (e) {
    post({ type: 'error', error: String(e?.message || e) });
  } finally {
    busy = false;
    if (finals.length) runJobs();
  }
}

function endUtterance() {
  if (utterLen > SR * 0.3) finals.push(concat(utter, utterLen));
  utter = []; utterLen = 0; speaking = false; silence = 0; speechRun = 0;
  runJobs();
}

function onAudio(samples) {
  const data = new Float32Array(carry.length + samples.length);
  data.set(carry); data.set(samples, carry.length);
  let i = 0;
  for (; i + FRAME <= data.length; i += FRAME) {
    const f = data.subarray(i, i + FRAME);
    let e = 0;
    for (let k = 0; k < FRAME; k++) e += f[k] * f[k];
    const rms = Math.sqrt(e / FRAME);
    const isSpeech = rms > Math.max(CFG.minRms, noise * 3);
    if (!isSpeech) noise = 0.95 * noise + 0.05 * rms;
    const copy = f.slice();
    if (speaking) {
      utter.push(copy); utterLen += FRAME;
      silence = isSpeech ? 0 : silence + 20;
      if (silence >= CFG.endSilenceMs || utterLen >= SR * CFG.maxUtteranceS) endUtterance();
    } else {
      preroll.push(copy);
      if (preroll.length > CFG.prerollMs / 20) preroll.shift();
      speechRun = isSpeech ? speechRun + 20 : 0;
      if (speechRun >= CFG.startSpeechMs) {
        speaking = true;
        utter = preroll; utterLen = preroll.length * FRAME; preroll = [];
      }
    }
  }
  carry = data.slice(i);
  const now = performance.now();
  if (speaking && now - lastPartial > CFG.partialEveryMs) {
    lastPartial = now;
    wantPartial = true;
    runJobs();
  }
}

self.onmessage = ({ data }) => {
  if (data.type === 'init') init(data);
  if (data.type === 'audio') onAudio(data.samples);
};
