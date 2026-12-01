# Allergy detector: development set

Versions evaluated (SHA-256):

| file | sha256 |
|---|---|
| allergy.py (detector and reply templates) | `7cc6981f327265212336f7a984577232e75d4a5b4b0813fef5bc12a9e9315f0b` |
| data set evaluated | `bdfd85d1413835e4488e01ba279e37dafe17ab2de9de611dabccd124164372ff` |
| data/allergy_dev.csv (development set) | `bdfd85d1413835e4488e01ba279e37dafe17ab2de9de611dabccd124164372ff` |
| data/allergen_matrix.csv | `9fe0e82d29be1a868ed0920f27c5e0218014c455c1eb974570d9f07a14b90e65` |

244 messages: 150 must trigger, 15 gluten preferences, 79 must be left alone.

| measure | result |
|---|---|
| recall on messages that must trigger | **150/150** = 100.0% (95% CI 97.5% to 100.0%) |
| allergen identified correctly (where an expected allergen is given) | 139/139 |
| gluten preference handled as a preference | 15/15 |
| false positives on messages that must be left alone | **0/79** = 0.0% (95% CI 0.0% to 4.6%) |

Replies checked: every triggered message, with and without an open booking. **Failing the reply safety check: 0.**

## By group

| language | must trigger: caught | left alone: correct |
|---|---|---|
| devanagari | 9/9 | 5/5 |
| en | 88/88 | 60/60 |
| hinglish | 36/36 | 11/11 |
| typo | 17/17 | 3/3 |

| kind of trigger | caught |
|---|---|
| avoid | 27/27 |
| contains | 16/16 |
| dish | 4/4 |
| emergency | 3/3 |
| medical | 46/46 |
| r1-symptom | 8/8 |
| r2-determiner | 3/3 |
| r2-mention | 2/2 |
| r3-typo-collapse | 5/5 |
| r4-hinglish-contains | 4/4 |
| r5-hinglish-avoid | 3/3 |
| r6-devanagari | 6/6 |
| safe-question | 3/3 |
| typo | 12/12 |
| unspecified | 8/8 |

## Misses and false positives

None.

## Before: where the OLD system (intent classifier alone) sent the messages that must trigger

| route | messages |
|---|---|
| menu | 49 |
| faq | 45 |
| out_of_scope | 23 |
| clarify | 21 |
| complaint | 12 |

None of these reached an allergen-aware handler (there was none).
