// Setup page: grants camera permission to the extension, shows the vocabulary, and
// tests the sign model live (webcam) or on a video file - same code path as in a meeting.
import { SignRecognizer } from '../shared/sign-recognizer.js';
import { SentenceBuilder } from '../shared/sentence-builder.js';
import { formatSlot } from '../shared/candidates.js';
import { DEFAULT_SETTINGS } from '../shared/config.js';
import { ruleBasedSentence } from '../shared/sentence-builder.js';
import { runEval, summarize, toCSV } from '../shared/sentence-eval.js';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');
const results = []; // also read by automated tests (window.__signbridge)
window.__signbridge = { results, sentences: [], ready: false, done: false };

const log = (t) => {
  $('log').textContent = `${t}\n${$('log').textContent}`.slice(0, 8000);
};

// ---------------------------------------------------------------- vocabulary
fetch(chrome.runtime.getURL('models/sign/sign_config.json'))
  .then((r) => (r.ok ? r.json() : Promise.reject(new Error('no model'))))
  .then((cfg) => {
    const signs = cfg.labels.filter((l) => l !== cfg.none_label);
    $('signs').replaceChildren(...signs.map((s) => Object.assign(document.createElement('span'), { textContent: s })));
    $('signcount').textContent = `(${signs.length})`;
  })
  .catch(() => { $('signs').textContent = 'No sign model in this build yet (run export_onnx.py, then npm run build).'; });

// ---------------------------------------------------------------- camera permission
async function grant() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    $('stage').classList.add('mirror');
    $('msg').textContent = 'Camera allowed. You can close this tab and press Start in the popup, or test below.';
    $('test').disabled = false;
    return true;
  } catch (e) {
    $('msg').textContent = `Camera blocked: ${e.message}`;
    return false;
  }
}
$('grant').addEventListener('click', grant);

// ---------------------------------------------------------------- drawing
const EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
function draw(lm) {
  if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.lineWidth = 2;
  lm.hands.forEach((h) => {
    ctx.strokeStyle = '#00e676';
    for (const [a, b] of EDGES) { ctx.beginPath(); ctx.moveTo(h[a].x * W, h[a].y * H); ctx.lineTo(h[b].x * W, h[b].y * H); ctx.stroke(); }
  });
  ctx.fillStyle = '#2979ff';
  lm.pose?.slice(0, 23).forEach((p) => ctx.fillRect(p.x * W - 3, p.y * H - 3, 6, 6));
  ctx.fillStyle = '#ffab00';
  lm.face?.forEach((p, i) => { if (i % 8 === 0) ctx.fillRect(p.x * W - 1, p.y * H - 1, 2, 2); });
}

// ---------------------------------------------------------------- recognition
let rec = null;
let sentences = null;
const words = [];
let lastWord = 0;

async function ensureRecognizer() {
  if (rec) return rec;
  // same choice as in meetings (popup: "Smarter sentences with Gemini Nano")
  const { settings } = await chrome.storage.local.get('settings');
  const st = { ...DEFAULT_SETTINGS, ...settings };
  sentences = new SentenceBuilder({ useLLM: !!st.useLLM, myName: st.myName });
  log(`sentence builder: ${await sentences.init()}`);
  const r = new SignRecognizer({
    onPrediction: (p) => {
      results.push({ label: p.label, confidence: p.confidence, top: p.top, slot: p.slot, frames: p.frames, t: video.currentTime });
      const verdict = p.slot ? `-> ${formatSlot(p.slot)}` : '-> rejected';
      log(`${p.top.slice(0, 3).map((t) => `${t.label} ${t.p.toFixed(2)}`).join(' | ')}  ${verdict}  (${p.frames} frames)`);
    },
    onWord: ({ slot }) => {
      words.push(slot); lastWord = performance.now();
      $('words').textContent = `${words.map(formatSlot).join(' ')} …`;
    },
  });
  await r.init((t) => { $('msg').textContent = t; });
  log(`face landmarks: ${r.useFace ? 'on' : 'off (model trained without face)'}`);
  rec = r;
  window.__signbridge.ready = true;
  return rec;
}

async function finishSentence(force = false) {
  if (!words.length || (rec.signing && !force)) return;
  if (!force && performance.now() - lastWord < 2000) return;
  const g = words.splice(0);
  const { text: s, glosses, unsure, by } = await sentences.build(g);
  window.__signbridge.sentences.push(s);
  $('sentence').textContent = unsure.length ? `${s}  (not sure: ${unsure.map((a) => a.join(' or ')).join(', ')})` : s;
  $('words').textContent = `signed: ${glosses.join(' ')}  ·  sentence by ${by}`;
}

let loopToken = 0;
function runLoop({ isFile }) {
  const token = ++loopToken;
  let frames = 0, t0 = performance.now();
  let busy = null; // promise of the frame being processed
  const step = async () => {
    if (token !== loopToken || (isFile && video.ended)) return;
    if (video.readyState >= 2 && !video.paused) {
      busy = rec.processFrame(video, performance.now());
      const lm = await busy;
      draw(lm);
      frames++;
      const el = $('state');
      el.textContent = rec.signing ? 'SIGNING' : 'waiting for hands';
      el.classList.toggle('on', rec.signing);
      if (performance.now() - t0 > 1000) { $('fps').textContent = `${frames} fps`; frames = 0; t0 = performance.now(); }
      await finishSentence();
    }
    if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(step);
    else requestAnimationFrame(step);
  };
  if (isFile) {
    // no more video frames arrive after the end, so finish from the 'ended' event
    video.addEventListener('ended', async () => {
      if (token !== loopToken) return;
      await busy;
      await rec.flush();          // the clip may end while the hands are still up
      await finishSentence(true);
      $('state').textContent = 'video finished';
      window.__signbridge.done = true;
    }, { once: true });
  }
  step();
}

$('test').addEventListener('click', async () => {
  $('test').disabled = true;
  try {
    await ensureRecognizer();
  } catch (e) { $('msg').textContent = e.message; $('test').disabled = false; return; }
  if (!video.srcObject && !(await grant())) return;
  $('msg').textContent = 'Sign one word, then drop your hands.';
  runLoop({ isFile: false });
});

$('file').addEventListener('change', async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  try {
    await ensureRecognizer();
  } catch (err) { $('msg').textContent = err.message; return; }
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  video.src = URL.createObjectURL(f);
  video.playbackRate = 0.75; // gives MediaPipe time for every frame on slower laptops
  $('stage').classList.remove('mirror');
  rec.reset();
  window.__signbridge.done = false;
  $('msg').textContent = `Playing ${f.name}`;
  await video.play();
  runLoop({ isFile: true });
});

$('nano').addEventListener('click', async () => {
  if (typeof LanguageModel === 'undefined') { $('msg').textContent = 'Prompt API not available in this Chrome - rule-based sentences will be used.'; return; }
  const a = await LanguageModel.availability();
  if (a === 'downloadable' || a === 'downloading') {
    $('msg').textContent = 'Downloading Gemini Nano...';
    await LanguageModel.create({ monitor(m) { m.addEventListener('downloadprogress', (e) => { $('msg').textContent = `Downloading Gemini Nano ${Math.round(e.loaded * 100)}%`; }); } });
    $('msg').textContent = 'Gemini Nano ready.';
  } else {
    $('msg').textContent = `Gemini Nano: ${a}`;
  }
});

// ---------------------------------------------------------------- rules vs Gemini Nano
let cmpRows = null, cmpNames = [];
$('cmpRun').addEventListener('click', async () => {
  $('cmpRun').disabled = true;
  $('cmpSummary').textContent = 'Checking Gemini Nano...';
  const nano = new SentenceBuilder({ useLLM: true });
  const mode = await nano.init();
  const builders = { rules: (g) => ruleBasedSentence(g) };
  if (mode === 'gemini-nano') {
    // a reply that fell back to the rules (timeout/error) is marked, so it is not counted as Nano's work
    builders.nano = async (g) => { const r = await nano.build(g); return r.by === 'gemini-nano' ? r.text : `[fallback] ${r.text}`; };
  }
  cmpNames = Object.keys(builders);
  $('cmpSummary').textContent = mode === 'gemini-nano' ? 'Running (Gemini Nano takes ~1 s per sentence)...'
    : `Gemini Nano not available here (${mode}), running the rules only.`;
  cmpRows = await runEval(builders);
  const sum = summarize(cmpRows, cmpNames);
  const f = ({ ok, total }) => `${ok}/${total}`;
  const line = (n, label) => `${label}: open ${f(sum[n].open)}, known phrases ${f(sum[n].known)}, all ${f(sum[n].all)}`;
  const nanoMs = cmpRows.reduce((a, r) => a + (r.nano_ms || 0), 0) / cmpRows.length;
  $('cmpSummary').textContent = [line('rules', 'Rules'), sum.nano ? `${line('nano', 'Gemini Nano')} (avg ${Math.round(nanoMs)} ms)` : mode]
    .join('   ·   ');
  const cell = (r, n) => {
    const td = document.createElement('td');
    if (!(n in r)) { td.textContent = '-'; td.className = 'muted'; return td; }
    td.textContent = `${r[`${n}_match`] ? '✓' : '✗'} ${r[n]}`;
    td.className = r[`${n}_match`] ? 'ok' : 'bad';
    return td;
  };
  $('cmpTable').tBodies[0].replaceChildren(...cmpRows.map((r) => {
    const tr = document.createElement('tr');
    const gl = Object.assign(document.createElement('td'), { className: 'gl', textContent: r.glosses + (r.known ? '  (known)' : '') });
    tr.append(gl, cell(r, 'rules'), cell(r, 'nano'), Object.assign(document.createElement('td'), { textContent: r.refs.join(' / '), className: 'muted' }));
    return tr;
  }));
  $('cmpTable').hidden = false;
  $('cmpCsv').disabled = false;
  $('cmpRun').disabled = false;
  window.__signbridge.comparison = { rows: cmpRows, summary: sum };
});
$('cmpCsv').addEventListener('click', () => {
  const blob = new Blob([toCSV(cmpRows, cmpNames)], { type: 'text/csv' });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'sentence_builders_comparison.csv' });
  a.click();
  URL.revokeObjectURL(a.href);
});
