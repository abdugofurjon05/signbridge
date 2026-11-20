// Service worker: starts/stops the offscreen document and relays captions to the meeting tab.
import { MSG } from '../shared/config.js';

const OFFSCREEN = 'offscreen.html';

async function hasOffscreen() {
  const ctx = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  return ctx.length > 0;
}

async function ensureOffscreen() {
  if (await hasOffscreen()) return;
  await chrome.offscreen.createDocument({
    url: OFFSCREEN,
    reasons: ['USER_MEDIA', 'AUDIO_PLAYBACK'],
    justification: 'Capture meeting audio and the webcam to create captions locally on this computer.',
  });
}

// The offscreen page needs a moment to load its scripts after createDocument().
async function sendToOffscreen(message, tries = 20) {
  for (let i = 0; ; i++) {
    try {
      return await chrome.runtime.sendMessage({ target: 'offscreen', ...message });
    } catch (e) {
      if (i >= tries || !String(e?.message).includes('Receiving end does not exist')) throw e;
      await new Promise((r) => setTimeout(r, 100));
    }
  }
}

async function getSession() {
  return (await chrome.storage.session.get(['activeTabId', 'status'])) || {};
}

async function start({ tabId, streamId, settings }) {
  await stop();
  await ensureOffscreen();
  await chrome.storage.session.set({ activeTabId: tabId, status: { running: true, text: 'Starting...' } });
  const res = await sendToOffscreen({ type: MSG.OFFSCREEN_START, streamId, settings });
  if (!res?.ok) {
    await stop();
    throw new Error(res?.error || 'offscreen failed to start');
  }
  chrome.action.setBadgeText({ text: 'ON', tabId });
  chrome.action.setBadgeBackgroundColor({ color: '#1a7f37' });
}

async function stop() {
  const { activeTabId } = await getSession();
  if (await hasOffscreen()) {
    try { await sendToOffscreen({ type: MSG.OFFSCREEN_STOP }, 2); } catch { /* ignore */ }
    await chrome.offscreen.closeDocument();
  }
  if (activeTabId != null) {
    chrome.action.setBadgeText({ text: '', tabId: activeTabId }).catch(() => {});
    chrome.tabs.sendMessage(activeTabId, { type: MSG.CAPTION, kind: 'clear' }).catch(() => {});
  }
  await chrome.storage.session.set({ activeTabId: null, status: { running: false, text: 'Stopped' } });
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.target !== 'background') return;
  (async () => {
    switch (msg.type) {
      case MSG.START: await start(msg); return { ok: true };
      case MSG.STOP: await stop(); return { ok: true };
      case MSG.GET_STATUS: return getSession();
      case MSG.STATUS: {
        const { status } = await getSession();
        await chrome.storage.session.set({ status: { ...status, ...msg.status } });
        return { ok: true };
      }
      case MSG.CAPTION: {
        const { activeTabId } = await getSession();
        if (activeTabId != null) await chrome.tabs.sendMessage(activeTabId, { ...msg, target: undefined }).catch(() => {});
        return { ok: true };
      }
      default: return { ok: false, error: `unknown message ${msg.type}` };
    }
  })().then(sendResponse, (e) => sendResponse({ ok: false, error: String(e?.message || e) }));
  return true; // async response
});

// Stop when the meeting tab closes.
chrome.tabs.onRemoved.addListener(async (tabId) => {
  const { activeTabId } = await getSession();
  if (tabId === activeTabId) stop();
});
