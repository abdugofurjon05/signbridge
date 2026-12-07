// Turns recognised sign glosses (e.g. ["ME", "GO", "STORE", "TOMORROW"]) into a sentence.
// 1) Chrome's built-in Gemini Nano (Prompt API) if this computer supports it - free, on-device.
// 2) Otherwise a simple rule-based fallback, so the extension always works.
// Swap in your own model later by replacing build().
// Each sign can come with alternatives (see candidates.js): the guess that forms a known phrase
// wins; Gemini Nano is told about the alternatives and picks the one that fits the sentence.
import { isUnsure } from './candidates.js';

const QUESTION = new Set(['WHAT', 'WHERE', 'WHO', 'WHY', 'HOW', 'WHEN', 'WHICH', 'QUESTION']);

// Gloss -> English word(s) used by the rule-based fallback.
const WORDS = {
  ME: 'I', YOU: 'you', WE: 'we', 'THANK-YOU': 'thank you', 'DONT-KNOW': "don't know",
  'NOT-UNDERSTAND': "don't understand", FINISH: 'finished', REPEAT: 'again', OK: 'OK', TIME: 'time',
};
const POSSESSIVE = { ME: 'my', YOU: 'your', WE: 'our' };
const ADJECTIVE = new Set(['DEAF', 'GOOD', 'BAD', 'SORRY', 'SLOW', 'OK', 'FINISH']);
const BE = { ME: 'am', YOU: 'are', WE: 'are' };
// Whole-phrase templates for very common short sentences.
const TEMPLATES = [
  [['YOU', 'NAME', 'WHAT'], 'What is your name?'],
  [['WHAT', 'YOU', 'NAME'], 'What is your name?'],
  [['ME', 'NOT-UNDERSTAND'], "I don't understand."],
  [['ME', 'DONT-KNOW'], "I don't know."],
  [['PLEASE', 'REPEAT'], 'Please repeat that.'],
  [['REPEAT', 'PLEASE'], 'Please repeat that.'],
  [['PLEASE', 'SLOW'], 'Please slow down.'],
  [['SLOW', 'PLEASE'], 'Please slow down.'],
  [['ME', 'NEED', 'HELP'], 'I need help.'],
  [['WAIT', 'PLEASE'], 'Please wait.'],
  [['PLEASE', 'WAIT'], 'Please wait.'],
  [['SEE', 'YOU', 'LATER'], 'See you later.'],
  [['MEETING', 'FINISH'], 'The meeting is finished.'],
  [['HOW', 'YOU'], 'How are you?'],
  [['HELLO', 'HOW', 'YOU'], 'Hello, how are you?'],
  [['ME', 'GOOD'], 'I am good.'],
  [['ME', 'GOOD', 'THANK-YOU'], 'I am good, thank you.'],
  [['GOOD', 'THANK-YOU'], 'Good, thank you.'],
  [['ME', 'UNDERSTAND'], 'I understand.'],
  [['YOU', 'UNDERSTAND'], 'Do you understand?'],
  [['ME', 'DEAF'], 'I am deaf.'],
  [['THANK-YOU', 'GOODBYE'], 'Thank you, goodbye.'],
  [['MEETING', 'WHEN'], 'When is the meeting?'],
  [['MEETING', 'TIME', 'WHAT'], 'What time is the meeting?'],
  [['ME', 'NEED', 'TIME'], 'I need time.'],
  [['WAIT', 'ME', 'THINK'], 'Wait, let me think.'],
];
// Names are fingerspelled in ASL, which our model cannot read. Instead the user types their name
// once in the popup, and signing ME NAME fills it in. Only used when a name is set.
const NAME_TEMPLATES = [
  [['ME', 'NAME'], 'My name is {name}.'],
  [['HELLO', 'ME', 'NAME'], 'Hello, my name is {name}.'],
];
/** trimmed, single spaces, at most 40 characters ('' if not set) */
export const cleanName = (n) => String(n ?? '').replace(/\s+/g, ' ').trim().slice(0, 40);

const dedup = (g) => g.filter((x, i) => i === 0 || x !== g[i - 1]);
const sameSeq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const matchTemplate = (glosses, name = '') => {
  const g = dedup(glosses);
  const named = name && NAME_TEMPLATES.find(([pat]) => sameSeq(pat, g));
  return named ? [named[0], named[1].replace('{name}', name)] : TEMPLATES.find(([pat]) => sameSeq(pat, g));
};
/** true if the rule-based builder has a fixed sentence for exactly these glosses */
export const isKnownPhrase = (glosses) => !!matchTemplate(glosses.map((g) => g.toUpperCase()));

const TEMPLATE_BONUS = 2.0;    // in log-probability: a known phrase beats a ~7x more likely single guess
const MAX_COMBINATIONS = 729;  // 3 alternatives in 6 signs; longer unsure sentences keep the best guesses

/**
 * Choose one sign per slot. slots: strings, or {label, alts:[{label,p}]} from candidates.js.
 * @returns {{glosses: string[], unsure: string[][]}} unsure = alternatives the context could not decide
 */
export function resolveSlots(slots, { name = '' } = {}) {
  const choices = slots.map((s) => (typeof s === 'string' ? [{ label: s, p: 1 }]
    : s.alts?.length ? s.alts : [{ label: s.label, p: 1 }]));
  const best = choices.map((c) => c[0].label);
  const total = choices.reduce((n, c) => n * c.length, 1);
  const unsureOf = (matched) => (matched ? [] : slots.filter(isUnsure).map((s) => s.alts.map((a) => a.label)));
  if (total === 1 || total > MAX_COMBINATIONS) return { glosses: best, unsure: unsureOf(false) };
  let top = { score: -Infinity, glosses: best, matched: false };
  let phrases = 0; // how many combinations form a known phrase
  const walk = (i, picked, score) => {
    if (i === choices.length) {
      const matched = !!matchTemplate(picked, name);
      if (matched) phrases++;
      const s = score + (matched ? TEMPLATE_BONUS : 0);
      if (s > top.score) top = { score: s, glosses: [...picked], matched };
      return;
    }
    for (const c of choices[i]) { picked.push(c.label); walk(i + 1, picked, score + Math.log(Math.max(c.p, 1e-6))); picked.pop(); }
  };
  walk(0, [], 0);
  // the context only decided if exactly ONE combination is a known phrase (ME UNDERSTAND vs
  // ME NOT-UNDERSTAND are both phrases: then the model's probabilities chose, and it stays unsure)
  return { glosses: top.glosses, unsure: unsureOf(top.matched && phrases === 1) };
}

/** Simple, predictable glosses -> English rules (used when Gemini Nano is not available). */
export function ruleBasedSentence(glosses, { name = '' } = {}) {
  if (!glosses.length) return '';
  // drop immediate repeats (the same sign recognised twice)
  const clean = dedup(glosses.map((x) => x.toUpperCase()));
  const t = matchTemplate(clean, cleanName(name));
  if (t) return t[1];
  const isQuestion = clean.some((x) => QUESTION.has(x));
  let order = clean;
  // ASL often puts the question word at the END ("YOU WORK WHERE") -> move it to the front
  if (isQuestion && QUESTION.has(order[order.length - 1]) && order.length > 1) {
    order = [order[order.length - 1], ...order.slice(0, -1)];
  }
  const out = [];
  for (let i = 0; i < order.length; i++) {
    const w = order[i], next = order[i + 1];
    if (POSSESSIVE[w] && next === 'NAME') { out.push(POSSESSIVE[w]); continue; }
    out.push(WORDS[w] || w.replace(/[-_]+/g, ' ').toLowerCase());
    if (BE[w] && next && ADJECTIVE.has(next)) out.push(BE[w]);          // ME DEAF -> I am deaf
    // WHERE YOU WORK -> Where do you work
    if (i === 0 && QUESTION.has(w) && BE[next] && order[i + 2] && !ADJECTIVE.has(order[i + 2]) && order[i + 2] !== 'NAME') out.push('do');
  }
  let s = out.join(' ');
  s = s.charAt(0).toUpperCase() + s.slice(1);
  return s + (isQuestion ? '?' : '.');
}

const withTimeout = (p, ms) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), ms))]);

export class SentenceBuilder {
  constructor({ language = 'English', useLLM = true, myName = '' } = {}) {
    this.language = language;
    this.useLLM = useLLM;
    this.name = cleanName(myName); // filled in for ME NAME (see NAME_TEMPLATES)
    this.session = null;
  }

  async init() {
    if (!this.useLLM || typeof LanguageModel === 'undefined') return 'rules';
    try {
      const availability = await LanguageModel.availability();
      if (availability !== 'available') return `rules (Gemini Nano: ${availability})`;
      this.session = await LanguageModel.create({
        initialPrompts: [{
          role: 'system',
          content: `You convert sign language glosses into one short, natural ${this.language} sentence. ` +
            'Glosses are in sign language word order, without tense or articles. Keep the meaning, do not add facts. ' +
            'A gloss like GOOD|THANK-YOU means the recognizer was unsure between those signs: use the one that fits best. ' +
            'Reply with the sentence only.',
        }],
      });
      return 'gemini-nano';
    } catch (e) {
      console.warn('[SignBridge] Prompt API unavailable', e);
      return 'rules';
    }
  }

  /**
   * @param {Array<string|{label:string, alts:Array}>} slots recognised signs (with alternatives)
   * @returns {Promise<{text:string, glosses:string[], unsure:string[][], by:'rules'|'gemini-nano'}>}
   *   glosses = the signs chosen per slot, unsure = alternatives nobody could decide
   */
  async build(slots) {
    const opts = { name: this.name };
    const { glosses, unsure } = resolveSlots(slots, opts);
    const fallback = { text: ruleBasedSentence(glosses, opts), glosses, unsure, by: 'rules' };
    // name phrases always come from the rules: Gemini Nano does not know the user's name
    const namePhrase = this.name && NAME_TEMPLATES.some(([pat]) => sameSeq(pat, dedup(glosses)));
    if (!this.session || slots.length < 2 || namePhrase) return fallback;
    // known phrase -> its chosen signs; otherwise show Gemini the alternatives (GOOD|THANK-YOU)
    const words = unsure.length
      ? slots.map((s, i) => (isUnsure(s) ? s.alts.map((a) => a.label).join('|') : glosses[i]))
      : glosses;
    try {
      const s = await this.session.clone();
      const reply = await withTimeout(s.prompt(`Glosses: ${words.join(' ')}`), 4000);
      s.destroy?.();
      const line = String(reply).trim().split('\n')[0];
      // Gemini chose by context; we cannot tell which sign it picked, so keep the hint for the deaf user
      return line ? { text: line, glosses, unsure, by: 'gemini-nano' } : fallback;
    } catch {
      return fallback;
    }
  }
}
