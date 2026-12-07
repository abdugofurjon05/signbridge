// npm test  (Node's built-in test runner, no extra packages)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { candidatesOf, toSlot, formatSlot, isUnsure } from '../src/shared/candidates.js';
import { resolveSlots, ruleBasedSentence, SentenceBuilder } from '../src/shared/sentence-builder.js';

const NONE = '_none';
const cfg = (noneP = 0) => ({ threshold: 0.55, noneLabel: NONE, noneP });
const top = (...pairs) => pairs.map(([label, p]) => ({ label, p }));
const slot = (...pairs) => ({ label: pairs[0][0], p: pairs[0][1], alts: top(...pairs) });

test('candidatesOf keeps close runner-ups only, never _none', () => {
  const c = candidatesOf(top(['GOOD', 0.5], [NONE, 0.3], ['THANK-YOU', 0.18], ['YES', 0.02]), NONE);
  assert.deepEqual(c.map((x) => x.label), ['GOOD', 'THANK-YOU']);
  // 0.16 >= minP but < 35% of 0.9: too far behind
  assert.deepEqual(candidatesOf(top(['HELLO', 0.9], ['WHO', 0.16]), NONE).map((x) => x.label), ['HELLO']);
});

test('toSlot: a sure sign is accepted with no alternatives', () => {
  const s = toSlot(top(['HELLO', 0.92], ['GOODBYE', 0.04]), cfg());
  assert.equal(s.label, 'HELLO');
  assert.equal(isUnsure(s), false);
  assert.equal(formatSlot(s), 'HELLO');
});

test('toSlot: sure but with a close runner-up keeps both', () => {
  const s = toSlot(top(['GOOD', 0.6], ['THANK-YOU', 0.3]), cfg());
  assert.equal(formatSlot(s), 'GOOD/THANK-YOU?');
});

test('toSlot: no single sure sign, but clearly one of two -> accepted as unsure (was rejected before)', () => {
  const s = toSlot(top(['GOOD', 0.42], ['THANK-YOU', 0.38], [NONE, 0.1]), cfg(0.1));
  assert.ok(s);
  assert.equal(formatSlot(s), 'GOOD/THANK-YOU?');
});

test('toSlot: rejected when _none is likely, when _none wins, or when guesses are weak', () => {
  assert.equal(toSlot(top(['GOOD', 0.4], ['THANK-YOU', 0.3], [NONE, 0.25]), cfg(0.25)), null);
  assert.equal(toSlot(top([NONE, 0.7], ['GOOD', 0.2]), cfg(0.7)), null);
  assert.equal(toSlot(top(['GOOD', 0.3], ['THANK-YOU', 0.15]), cfg(0.05)), null);
  assert.equal(toSlot(top(['GOOD', 0.4]), cfg(0.05)), null); // one weak guess stays rejected
});

test('resolveSlots: a known phrase picks the less likely guess and settles it', () => {
  const r = resolveSlots(['ME', slot(['THANK-YOU', 0.5], ['GOOD', 0.4])]);
  assert.deepEqual(r.glosses, ['ME', 'GOOD']);
  assert.deepEqual(r.unsure, []);
  assert.equal(ruleBasedSentence(r.glosses), 'I am good.');
});

test('resolveSlots: two guesses that both make phrases stay unsure (probability decides)', () => {
  const r = resolveSlots(['ME', slot(['UNDERSTAND', 0.5], ['NOT-UNDERSTAND', 0.4])]);
  assert.deepEqual(r.glosses, ['ME', 'UNDERSTAND']);
  assert.deepEqual(r.unsure, [['UNDERSTAND', 'NOT-UNDERSTAND']]);
});

test('resolveSlots: no phrase -> best guesses, unsure listed', () => {
  const r = resolveSlots(['HELLO', slot(['YESTERDAY', 0.5], ['TOMORROW', 0.35])]);
  assert.deepEqual(r.glosses, ['HELLO', 'YESTERDAY']);
  assert.deepEqual(r.unsure, [['YESTERDAY', 'TOMORROW']]);
});

test('resolveSlots: plain strings still work, long unsure sentences fall back to best guesses', () => {
  assert.deepEqual(resolveSlots(['PLEASE', 'REPEAT']), { glosses: ['PLEASE', 'REPEAT'], unsure: [] });
  const many = Array.from({ length: 7 }, () => slot(['GOOD', 0.5], ['THANK-YOU', 0.3], ['YES', 0.2]));
  const r = resolveSlots(many);
  assert.deepEqual(r.glosses, Array(7).fill('GOOD'));
  assert.equal(r.unsure.length, 7);
});

test('SentenceBuilder without Gemini Nano returns text + unsure', async () => {
  const b = new SentenceBuilder({ useLLM: false });
  assert.equal(await b.init(), 'rules');
  assert.deepEqual(await b.build(['ME', slot(['THANK-YOU', 0.5], ['GOOD', 0.4])]),
    { text: 'I am good.', glosses: ['ME', 'GOOD'], unsure: [], by: 'rules' });
  assert.deepEqual(await b.build(['PLEASE', 'REPEAT']),
    { text: 'Please repeat that.', glosses: ['PLEASE', 'REPEAT'], unsure: [], by: 'rules' });
});

test('ME NAME fills in the name from the popup; without a name nothing changes', async () => {
  assert.equal(ruleBasedSentence(['ME', 'NAME'], { name: '  Abdurahmon ' }), 'My name is Abdurahmon.');
  assert.equal(ruleBasedSentence(['HELLO', 'ME', 'NAME'], { name: 'John' }), 'Hello, my name is John.');
  assert.equal(ruleBasedSentence(['ME', 'NAME']), 'My name.');
  // the name phrase also helps to settle an unsure sign (NAME vs a look-alike)
  const b = new SentenceBuilder({ useLLM: false, myName: 'John' });
  const r = await b.build(['HELLO', 'ME', slot(['WHO', 0.5], ['NAME', 0.4])]);
  assert.equal(r.text, 'Hello, my name is John.');
  assert.deepEqual(r.unsure, []);
});
