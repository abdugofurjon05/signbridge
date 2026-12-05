import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EVAL_SET, normalize, matchesRef, runEval, summarize, toCSV } from '../src/shared/sentence-eval.js';
import { ruleBasedSentence, isKnownPhrase } from '../src/shared/sentence-builder.js';

test('normalize ignores case, punctuation and contractions', () => {
  assert.equal(normalize("I'm sorry."), normalize('i am sorry'));
  assert.equal(normalize("Sorry, I don't understand."), normalize('Sorry I do not understand'));
  assert.ok(matchesRef('OK thanks goodbye', ['OK, thank you, goodbye.']));
  assert.ok(!matchesRef('You understand I.', ['Do you understand me?']));
});

test('eval set only uses signs the model knows, and has both groups', () => {
  const vocab = new Set(['BAD', 'DEAF', 'DONT-KNOW', 'FINISH', 'GOOD', 'GOODBYE', 'HELLO', 'HELP', 'HOW', 'KNOW', 'LATER',
    'ME', 'MEETING', 'NAME', 'NEED', 'NO', 'NOT-UNDERSTAND', 'OK', 'PLEASE', 'REPEAT', 'SLOW', 'SORRY', 'THANK-YOU',
    'THINK', 'TIME', 'TODAY', 'TOMORROW', 'UNDERSTAND', 'WAIT', 'WANT', 'WE', 'WHAT', 'WHEN', 'WHERE', 'WHO', 'WHY',
    'WORK', 'YES', 'YESTERDAY', 'YOU']);
  for (const it of EVAL_SET) for (const g of it.glosses) assert.ok(vocab.has(g), g);
  assert.ok(EVAL_SET.filter((i) => isKnownPhrase(i.glosses)).length >= 10);
  assert.ok(EVAL_SET.filter((i) => !isKnownPhrase(i.glosses)).length >= 20);
});

test('rules get every known phrase right (sanity check of the scorer)', async () => {
  const rows = await runEval({ rules: (g) => ruleBasedSentence(g) });
  const s = summarize(rows, ['rules']);
  assert.equal(s.rules.known.ok, s.rules.known.total);
  assert.match(toCSV(rows, ['rules']).split('\n')[0], /rules_meaning_ok/);
});
