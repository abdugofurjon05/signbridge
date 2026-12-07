// Default settings (popup saves user changes to chrome.storage.local).
export const DEFAULT_SETTINGS = {
  speech: true,          // other people's speech -> captions for the deaf user
  sign: true,            // deaf user's signing -> captions for everyone
  burnIn: true,          // draw sign captions into the deaf user's outgoing camera video
  sttModel: 'onnx-community/whisper-base',
  sttLanguage: 'english', // whisper language name, or 'auto'
  sentenceLanguage: 'English',
  useLLM: false,          // Gemini Nano rewrites sentences: nicer English, but it can change the meaning,
                          // and only strong PCs have it. Off = our rule-based builder (same on every PC).
  myName: '',             // typed once in the popup; signing ME NAME -> "My name is <myName>."
  useFace: true,          // face landmarks (better accuracy, slower)
};

export const MEETING_URL = /^https:\/\/(meet\.google\.com|([a-z0-9-]+\.)*zoom\.us)\//;

// Message types between extension parts
export const MSG = {
  START: 'START',                 // popup -> background
  STOP: 'STOP',                   // popup -> background
  GET_STATUS: 'GET_STATUS',       // popup -> background
  STATUS: 'STATUS',               // offscreen -> everyone
  CAPTION: 'CAPTION',             // offscreen -> background -> content script
  OFFSCREEN_START: 'OFFSCREEN_START',
  OFFSCREEN_STOP: 'OFFSCREEN_STOP',
};
