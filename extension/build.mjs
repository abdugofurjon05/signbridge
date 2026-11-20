// Bundles the extension into dist/ (load dist/ via chrome://extensions -> "Load unpacked").
import * as esbuild from 'esbuild';
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const dist = join(here, 'dist');
const watch = process.argv.includes('--watch');

rmSync(dist, { recursive: true, force: true });
mkdirSync(dist, { recursive: true });

// ---- static files
const statics = [
  ['manifest.json', 'manifest.json'],
  ['src/popup/popup.html', 'popup.html'],
  ['src/popup/popup.css', 'popup.css'],
  ['src/setup/setup.html', 'setup.html'],
  ['src/offscreen/offscreen.html', 'offscreen.html'],
  ['src/offscreen/audio-processor.js', 'audio-processor.js'],
  ['src/content/content.css', 'content.css'],
];
for (const [from, to] of statics) cpSync(join(here, from), join(dist, to));

// ---- models (sign model, Whisper, MediaPipe .task files)
if (existsSync(join(here, 'public'))) cpSync(join(here, 'public'), dist, { recursive: true });

// ---- WASM runtimes (must be local: extensions may not load code from a CDN)
function copyMatching(srcDir, dstDir, test) {
  if (!existsSync(srcDir)) { console.warn(`[warn] missing ${srcDir} - did you run npm install?`); return; }
  mkdirSync(dstDir, { recursive: true });
  for (const f of readdirSync(srcDir)) if (test(f)) cpSync(join(srcDir, f), join(dstDir, f));
}
const nm = join(here, 'node_modules');
const isOrt = (f) => f.startsWith('ort') && (f.endsWith('.wasm') || f.endsWith('.mjs'));
copyMatching(join(nm, 'onnxruntime-web/dist'), join(dist, 'ort'), isOrt);                 // sign model
copyMatching(join(nm, '@huggingface/transformers/dist'), join(dist, 'ort-tjs'), isOrt);   // Whisper
if (existsSync(join(nm, '@huggingface/transformers/node_modules/onnxruntime-web/dist'))) {
  copyMatching(join(nm, '@huggingface/transformers/node_modules/onnxruntime-web/dist'), join(dist, 'ort-tjs'), isOrt);
} else {
  copyMatching(join(nm, 'onnxruntime-web/dist'), join(dist, 'ort-tjs'), isOrt);
}
copyMatching(join(nm, '@mediapipe/tasks-vision/wasm'), join(dist, 'mediapipe/wasm'), () => true);

// ---- bundles
const common = { bundle: true, target: 'chrome116', logLevel: 'info', sourcemap: true, minify: !watch,
  loader: { '.json': 'json' }, define: { 'process.env.NODE_ENV': '"production"' } };
const builds = [
  // ES modules (extension pages + workers)
  { ...common, format: 'esm', entryPoints: {
      background: 'src/background/background.js',
      offscreen: 'src/offscreen/offscreen.js',
      'stt-worker': 'src/offscreen/stt-worker.js',
      popup: 'src/popup/popup.js',
      setup: 'src/setup/setup.js',
    }, outdir: dist, platform: 'browser' },
  // classic scripts injected into Meet / Zoom pages
  { ...common, format: 'iife', entryPoints: { content: 'src/content/content.js', inject: 'src/inject/inject.js' },
    outdir: dist, platform: 'browser' },
];

if (watch) {
  for (const b of builds) await (await esbuild.context(b)).watch();
  console.log('watching...');
} else {
  for (const b of builds) await esbuild.build(b);
  console.log(`built -> ${dist}`);
}
