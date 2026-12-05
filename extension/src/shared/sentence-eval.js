// Small test set for the sentence builders: rules vs Gemini Nano (setup page -> "Compare").
// Each item: signed glosses -> acceptable English sentences. "Known phrase" items are in the
// rule-based TEMPLATES (rules are right by construction there), so results are reported for
// both groups separately; the open group is the fair comparison.
import { isKnownPhrase } from './sentence-builder.js';

export const EVAL_SET = [
  // known phrases (in TEMPLATES)
  { glosses: ['ME', 'NOT-UNDERSTAND'], refs: ["I don't understand."] },
  { glosses: ['PLEASE', 'REPEAT'], refs: ['Please repeat that.', 'Please repeat.', 'Please repeat it.'] },
  { glosses: ['PLEASE', 'SLOW'], refs: ['Please slow down.', 'Please go slower.'] },
  { glosses: ['YOU', 'NAME', 'WHAT'], refs: ['What is your name?'] },
  { glosses: ['ME', 'NEED', 'HELP'], refs: ['I need help.'] },
  { glosses: ['MEETING', 'FINISH'], refs: ['The meeting is finished.', 'The meeting is over.', 'The meeting has finished.'] },
  { glosses: ['HOW', 'YOU'], refs: ['How are you?'] },
  { glosses: ['WAIT', 'PLEASE'], refs: ['Please wait.', 'Wait, please.'] },
  { glosses: ['ME', 'DONT-KNOW'], refs: ["I don't know."] },
  { glosses: ['MEETING', 'WHEN'], refs: ['When is the meeting?'] },
  { glosses: ['MEETING', 'TIME', 'WHAT'], refs: ['What time is the meeting?'] },
  { glosses: ['WAIT', 'ME', 'THINK'], refs: ['Wait, let me think.', "Wait, I'm thinking."] },
  // open sentences (no template: the builder has to work it out)
  { glosses: ['HELLO', 'ME', 'DEAF'], refs: ['Hello, I am deaf.'] },
  { glosses: ['ME', 'WORK', 'TODAY'], refs: ['I work today.', 'I am working today.'] },
  { glosses: ['MEETING', 'TOMORROW'], refs: ['The meeting is tomorrow.', 'Meeting tomorrow.'] },
  { glosses: ['YOU', 'WORK', 'WHERE'], refs: ['Where do you work?'] },
  { glosses: ['WE', 'MEETING', 'TODAY'], refs: ['We have a meeting today.', 'We are meeting today.', 'Our meeting is today.'] },
  { glosses: ['ME', 'WANT', 'HELP'], refs: ['I want help.'] },
  { glosses: ['YOU', 'UNDERSTAND', 'ME'], refs: ['Do you understand me?', 'You understand me?'] },
  { glosses: ['SORRY', 'ME', 'NOT-UNDERSTAND'], refs: ["Sorry, I don't understand."] },
  { glosses: ['THANK-YOU', 'MEETING', 'GOOD'], refs: ['Thank you, the meeting was good.', 'Thank you, good meeting.'] },
  { glosses: ['WHO', 'YOU'], refs: ['Who are you?'] },
  { glosses: ['WHY', 'MEETING', 'FINISH'], refs: ['Why is the meeting finished?', 'Why did the meeting finish?', 'Why is the meeting over?'] },
  { glosses: ['ME', 'THINK', 'YES'], refs: ['I think so.', 'I think yes.'] },
  { glosses: ['YESTERDAY', 'MEETING', 'BAD'], refs: ["Yesterday's meeting was bad.", 'The meeting yesterday was bad.'] },
  { glosses: ['TOMORROW', 'ME', 'WORK', 'NO'], refs: ["I am not working tomorrow.", "I don't work tomorrow.", "Tomorrow I don't work."] },
  { glosses: ['YOU', 'NEED', 'TIME'], refs: ['Do you need time?', 'You need time.', 'Do you need more time?'] },
  { glosses: ['ME', 'KNOW'], refs: ['I know.'] },
  { glosses: ['WE', 'FINISH'], refs: ['We are finished.', 'We finished.', 'We are done.'] },
  { glosses: ['OK', 'THANK-YOU', 'GOODBYE'], refs: ['OK, thank you, goodbye.', 'OK, thanks, goodbye.'] },
  { glosses: ['WHEN', 'YOU', 'FINISH'], refs: ['When will you finish?', 'When are you finished?', 'When do you finish?'] },
  { glosses: ['ME', 'SORRY'], refs: ["I'm sorry.", 'I am sorry.'] },
];

const CONTRACTIONS = {
  "i'm": 'i am', "don't": 'do not', "doesn't": 'does not', "didn't": 'did not', "you're": 'you are',
  "we're": 'we are', "it's": 'it is', "what's": 'what is', "can't": 'cannot', "let's": 'let us', okay: 'ok',
  thanks: 'thank you', 'good-bye': 'goodbye',
};

/** lower case, no punctuation, contractions expanded: "I'm sorry." == "i am sorry" */
export function normalize(s) {
  return String(s).toLowerCase().replace(/[’`]/g, "'")
    .split(/\s+/).map((w) => w.replace(/^[^\w']+|[^\w']+$/g, '')).filter(Boolean)
    .map((w) => CONTRACTIONS[w] || w).join(' ').replace(/'s\b/g, ' s').replace(/[^\w ]/g, '');
}

export const matchesRef = (sentence, refs) => refs.some((r) => normalize(r) === normalize(sentence));

/**
 * Run one or more builders over the set.
 * @param {Record<string, (glosses:string[]) => Promise<string>|string>} builders e.g. {rules, nano}
 */
export async function runEval(builders, set = EVAL_SET) {
  const rows = [];
  for (const item of set) {
    const row = { glosses: item.glosses.join(' '), refs: item.refs, known: isKnownPhrase(item.glosses) };
    for (const [name, fn] of Object.entries(builders)) {
      const t0 = Date.now();
      let out;
      try { out = await fn(item.glosses); } catch (e) { out = `ERROR: ${e.message}`; }
      row[name] = out;
      row[`${name}_match`] = matchesRef(out, item.refs);
      row[`${name}_ms`] = Date.now() - t0;
    }
    rows.push(row);
  }
  return rows;
}

/** {name: {all, known, open}} as "correct / total" counts */
export function summarize(rows, names) {
  const pick = (f) => rows.filter(f);
  const count = (rs, n) => ({ ok: rs.filter((r) => r[`${n}_match`]).length, total: rs.length });
  return Object.fromEntries(names.map((n) => [n, {
    all: count(rows, n), known: count(pick((r) => r.known), n), open: count(pick((r) => !r.known), n),
  }]));
}

/** CSV with empty columns for the team's own judgement ("meaning kept?"), since exact match is strict. */
export function toCSV(rows, names) {
  const q = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const head = ['glosses', 'known_phrase', 'references', ...names.flatMap((n) => [n, `${n}_exact_match`, `${n}_meaning_ok (fill in)`])];
  const lines = rows.map((r) => [r.glosses, r.known, r.refs.join(' | '), ...names.flatMap((n) => [r[n], r[`${n}_match`], ''])].map(q).join(','));
  return [head.map(q).join(','), ...lines].join('\n');
}
