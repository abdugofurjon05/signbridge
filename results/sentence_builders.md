# Sentence builders: our rules vs Gemini Nano

How the recognised signs (glosses) are turned into an English sentence. Two options in the extension:
our **rule-based builder** (word order rules + phrase templates, `extension/src/shared/sentence-builder.js`) and
Chrome's on-device **Gemini Nano** (Prompt API).

**Test set:** 32 signed sentences using only our 40 signs, each with one or more correct English versions
(`extension/src/shared/sentence-eval.js`). 12 are **known phrases** that are templates in our rules, so the rules
are right on them by construction. The other 20 are **open** sentences, which is the fair comparison.
Run on: Apple M5 MacBook, Chrome 158, setup page → "Run comparison". Raw rows: [`sentence_builders.csv`](sentence_builders.csv).

**Metrics:**
- *Exact match*: same as one of the references, ignoring case, punctuation and contractions (automatic, strict).
- *Meaning kept*: says what was signed, nothing changed or added (judged by hand).
- *Grammatical*: correct English sentence (judged by hand).

| Builder | Exact match, open | Exact match, all | Meaning kept | Grammatical | Time per sentence |
|---|---|---|---|---|---|
| **Our rules** (default) | 12/20 | 24/32 | **32/32** | 24/32 | < 1 ms |
| Gemini Nano (optional) | 8/20 | 17/32 | 29/32 | **32/32** | 355 ms |

**Gemini Nano changed the meaning in 3 of 32 sentences (9%):**

| Signed | Gemini Nano | Problem |
|---|---|---|
| WHO YOU | You are asking who. | question turned into a statement |
| WHEN YOU FINISH | Finish when you are done. | question turned into an order |
| ME WANT HELP | I need assistance. | WANT became "need" (same output as for ME NEED HELP) |

Its other misses on exact match are only rewording ("Please say that again.", "I apologize.", "I believe so.").

**Our rules never changed the meaning, but 8 of 32 sentences are broken English**, for example
"Who you?", "You understand I." and "Tomorrow I work no.", which a reader can still understand.

**Decision:** the rule-based builder stays the default; Gemini Nano is an opt-in switch in the popup
("Smarter sentences with Gemini Nano (may reword)"). For captions, a sentence that is clumsy but true is better
than a fluent one that says something the user did not sign. The deaf user also sees the signed words under each
sentence (`signed: ME GOOD`), so a wrong rewrite can be noticed.

**Notes / limits:** the meaning and grammar marks were proposed during development and should be checked by
the team. One borderline case: MEETING TOMORROW → "We're meeting tomorrow." adds a "we" that was not signed
(counted as meaning kept). 32 sentences is a small set. Gemini Nano's output can change between runs and Chrome
versions. Fixes to the rules' grammar must be measured on a **new** sentence set, not this one, otherwise the
rules are tested on the sentences they were tuned on.
