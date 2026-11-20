// Content script on Meet/Zoom: shows captions to the deaf user and passes
// sign captions to inject.js (page world), which draws them into the outgoing video.
import { MSG, DEFAULT_SETTINGS } from '../shared/config.js';

const toPage = (m) => window.postMessage({ __signbridge: true, ...m }, '*');

const root = document.createElement('div');
root.id = 'signbridge-overlay';
root.hidden = true;
const speechFinal = document.createElement('div');
speechFinal.className = 'sb-line sb-speech';
const speechPartial = document.createElement('div');
speechPartial.className = 'sb-line sb-partial';
const signLine = document.createElement('div');
signLine.className = 'sb-line sb-sign';
root.append(speechFinal, speechPartial, signLine);
document.documentElement.appendChild(root);

const history = [];
let hideTimer = null;

function show() {
  root.hidden = false;
  clearTimeout(hideTimer);
  hideTimer = setTimeout(() => { root.hidden = true; }, 15000);
}

function onSpeech(text, final) {
  if (final) {
    history.push(text);
    while (history.length > 2) history.shift();
    speechFinal.textContent = history.join(' ');
    speechPartial.textContent = '';
  } else {
    speechPartial.textContent = text;
  }
  show();
}

function onSign(text, final) {
  signLine.textContent = `🤟 ${text}`;
  signLine.classList.toggle('sb-final', !!final);
  toPage({ type: 'SIGN_CAPTION', text, final });
  show();
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type !== MSG.CAPTION) return;
  if (msg.kind === 'speech') onSpeech(msg.text, msg.final);
  else if (msg.kind === 'sign') onSign(msg.text, msg.final);
  else if (msg.kind === 'clear') {
    root.hidden = true;
    speechFinal.textContent = speechPartial.textContent = signLine.textContent = '';
    history.length = 0;
    toPage({ type: 'CLEAR' });
  }
});

async function syncSettings() {
  const { settings } = await chrome.storage.local.get('settings');
  toPage({ type: 'SETTINGS', burnIn: { ...DEFAULT_SETTINGS, ...settings }.burnIn });
}
chrome.storage.onChanged.addListener((c) => { if (c.settings) syncSettings(); });
syncSettings();
