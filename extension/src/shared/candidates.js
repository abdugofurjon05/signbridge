// When the sign model hesitates between similar signs (e.g. GOOD / THANK-YOU), keep its best few
// guesses instead of only the first one. The sentence builder then picks the guess that fits the
// sentence, and anything still unclear is shown as "GOOD/THANK-YOU?".
// Pure functions (no browser APIs) so they can be tested with `npm test`.

export const ALT_MIN_P = 0.15;    // a second guess needs at least this probability...
export const ALT_RATIO = 0.35;    // ...and at least this fraction of the best guess
export const MAX_ALTS = 3;
export const UNSURE_MAX_NONE = 0.2; // a "one of these signs" slot is only accepted if _none is unlikely

/** top: [{label, p}] sorted by p (highest first). Returns the real signs worth keeping as guesses. */
export function candidatesOf(top, noneLabel, { minP = ALT_MIN_P, ratio = ALT_RATIO, max = MAX_ALTS } = {}) {
  const signs = top.filter((t) => t.label !== noneLabel);
  if (!signs.length) return [];
  const best = signs[0].p;
  return signs.filter((t, i) => i === 0 || (t.p >= minP && t.p >= best * ratio)).slice(0, max);
}

/**
 * Turn one classified sign into a word slot, or null if it is rejected.
 *  - best guess >= threshold                       -> accepted (with close runner-ups as alternatives)
 *  - no single guess is sure, but together a few close guesses are, and _none is unlikely
 *                                                  -> accepted as "one of these" (e.g. GOOD 0.42, THANK-YOU 0.38)
 * @returns {{label:string, p:number, alts:Array<{label:string,p:number}>} | null}
 */
export function toSlot(top, { threshold, noneLabel, noneP = 0 }) {
  if (!top.length || top[0].label === noneLabel) return null;
  const alts = candidatesOf(top, noneLabel);
  if (!alts.length) return null;
  const slot = { label: alts[0].label, p: alts[0].p, alts };
  if (alts[0].p >= threshold) return slot;
  const together = alts.reduce((a, c) => a + c.p, 0);
  if (alts.length > 1 && together >= threshold && noneP < UNSURE_MAX_NONE) return slot;
  return null;
}

export const isUnsure = (slot) => typeof slot !== 'string' && (slot.alts?.length || 0) > 1;

/** "HELLO" or "GOOD/THANK-YOU?" */
export function formatSlot(slot) {
  if (typeof slot === 'string') return slot;
  return isUnsure(slot) ? `${slot.alts.map((a) => a.label).join('/')}?` : slot.label;
}
