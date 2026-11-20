// Turns recognised sign glosses (e.g. ["ME", "GO", "STORE", "TOMORROW"]) into a sentence.
// 1) Chrome's built-in Gemini Nano (Prompt API) if this computer supports it - free, on-device.
// 2) Otherwise a simple rule-based fallback, so the extension always works.
// Swap in your own model later by replacing build().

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
];

/** Simple, predictable glosses -> English rules (used when Gemini Nano is not available). */
export function ruleBasedSentence(glosses) {
  if (!glosses.length) return '';
  const g = glosses.map((x) => x.toUpperCase());
  // drop immediate repeats (the same sign recognised twice)
  const clean = g.filter((x, i) => i === 0 || x !== g[i - 1]);
  for (const [pat, out] of TEMPLATES) {
    if (pat.length === clean.length && pat.every((p, i) => p === clean[i])) return out;
  }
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
  constructor({ language = 'English', useLLM = true } = {}) {
    this.language = language;
    this.useLLM = useLLM;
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
            'Reply with the sentence only.',
        }],
      });
      return 'gemini-nano';
    } catch (e) {
      console.warn('[SignBridge] Prompt API unavailable', e);
      return 'rules';
    }
  }

  async build(glosses) {
    const fallback = ruleBasedSentence(glosses);
    if (!this.session || glosses.length < 2) return fallback;
    try {
      const s = await this.session.clone();
      const reply = await withTimeout(s.prompt(`Glosses: ${glosses.join(' ')}`), 4000);
      s.destroy?.();
      const line = String(reply).trim().split('\n')[0];
      return line || fallback;
    } catch {
      return fallback;
    }
  }
}
