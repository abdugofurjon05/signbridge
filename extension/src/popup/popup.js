import { DEFAULT_SETTINGS, MEETING_URL, MSG } from '../shared/config.js';

const $ = (id) => document.getElementById(id);
const toBackground = (m) => chrome.runtime.sendMessage({ target: 'background', ...m });
let settings = { ...DEFAULT_SETTINGS };
let running = false;

function render(status) {
  running = !!status?.running;
  $('toggle').textContent = running ? 'Stop' : 'Start';
  $('toggle').classList.toggle('stop', running);
  $('status').textContent = status?.text || '';
}

async function load() {
  const stored = (await chrome.storage.local.get('settings')).settings || {};
  settings = { ...DEFAULT_SETTINGS, ...stored };
  for (const k of ['speech', 'sign', 'burnIn', 'useLLM']) $(k).checked = !!settings[k];
  $('sttLanguage').value = settings.sttLanguage;
  $('myName').value = settings.myName || '';
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  $('where').textContent = MEETING_URL.test(tab?.url || '')
    ? 'Meeting tab detected.'
    : 'Open this on your Google Meet or Zoom (web) tab.';
  render((await toBackground({ type: MSG.GET_STATUS }))?.status);
}

async function save() {
  for (const k of ['speech', 'sign', 'burnIn', 'useLLM']) settings[k] = $(k).checked;
  settings.sttLanguage = $('sttLanguage').value;
  settings.myName = $('myName').value.trim();
  await chrome.storage.local.set({ settings });
}

async function cameraGranted() {
  try { return (await navigator.permissions.query({ name: 'camera' })).state === 'granted'; } catch { return false; }
}

async function start() {
  await save();
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) return;
  if (settings.sign && !(await cameraGranted())) {
    // Extension pages need camera permission once; the setup page asks for it.
    chrome.tabs.create({ url: chrome.runtime.getURL('setup.html') });
    return;
  }
  $('status').textContent = 'Starting...';
  let streamId = null;
  if (settings.speech) {
    try {
      streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
    } catch (e) {
      $('status').textContent = `Could not capture tab audio: ${e.message}`;
      return;
    }
  }
  const res = await toBackground({ type: MSG.START, tabId: tab.id, streamId, settings });
  if (!res?.ok) { $('status').textContent = `Error: ${res?.error}`; return; }
  render({ running: true, text: 'Loading models (first start can take ~20 s)...' });
}

$('toggle').addEventListener('click', async () => {
  if (running) { await toBackground({ type: MSG.STOP }); render({ running: false, text: 'Stopped' }); }
  else await start();
});
for (const id of ['speech', 'sign', 'burnIn', 'useLLM', 'sttLanguage', 'myName']) $(id).addEventListener('change', save);
$('setup').addEventListener('click', (e) => { e.preventDefault(); chrome.tabs.create({ url: chrome.runtime.getURL('setup.html') }); });

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === MSG.STATUS) render({ running: true, ...msg.status });
});

load();
