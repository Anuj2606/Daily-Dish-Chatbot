# Allergy detector: holdout error analysis and rules R1-R7

Status: diagnostic. Written after the single measured holdout run (`reports/allergy_holdout.md`, 19/25 = 76.0% recall, 4/5 gluten preference, 0/10 false positives, 0 unsafe replies, Phase 1 detector). The holdout is now a diagnostic set, not an independent test. It was not rerun after the rules below were added.

## Causes of the 6 missed triggers and 1 gluten-preference failure

| holdout id | cause | rule |
|---|---|---|
| H002, H005 | reaction words missing from the cue list; allergen only referred to indirectly | R1 |
| H011 | "all" between "avoid" and the allergen not allowed | R2 |
| H016 | Hinglish loan verb after the allergen ("... avoid karna hai"), and "contains" verbs far from the allergen | R4, R5 |
| H020 | Devanagari had no reaction words and no "contains" rule | R6 |
| H025 | five-letter doubled-letter typo skipped by fuzzy matching (6+ letters only); "makes me ill" not a cue | R1, R3 |
| H029 (gluten preference) | Devanagari gluten word missing from the allergen map; "फ्री" (free) not recognised, so the preference path never ran | R6 |

## Rules

* R1 (`allergy.py`): symptom words count as a reaction cue only when a strong allergen word (or Devanagari allergen) is present.
* R2: quantifiers and possessives may sit between an avoid or contains cue and the allergen; "mention" handled separately so "Does the menu mention egg curry prices?" is not a trigger.
* R3: exact match after collapsing doubled letters, for collapsed strong aliases of 5+ letters; a test scans every word of the real FAQ and knowledge texts for collisions.
* R4: Hinglish "contains" verbs within five words after the allergen.
* R5: "avoid / skip / chhod karna" after the allergen.
* R6: Devanagari allergen words, avoid and reaction words, a tightened contains rule, and "फ्री" routed to the gluten-preference path.
* R7 (`app.py`): the existing safety note is also appended to canned clarify / complaint / out-of-scope replies when an allergen word was mentioned or gluten-free food was asked for. Not added to smalltalk or booking replies.

Unchanged by design: reply templates, reply guard, thresholds, matrix, the rule that no reply recommends a dish as safe or contains a phone number.

## Evidence and limits

* Fresh development rows (a184-a244, 61 rows including false-positive probes and gluten-preference cases) were written for each rule; dev set now 244 rows: recall 150/150, 0/79 false positives, 15/15 gluten preference, 0 unsafe replies.
* 502 ordinary FAQ questions: no classification change versus the Phase 1 detector.
* The rules were designed after reading the holdout misses. Handling the 7 diagnosed messages is not evidence that unseen wording is handled. Expect recall on a fresh independent batch to be below the dev figure. A new independent batch is the only way to measure it.
* A rule-based detector has a coverage ceiling; novel wording will still slip through and then gets the safety note on the ordinary path.
