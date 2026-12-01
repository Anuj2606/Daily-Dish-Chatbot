# Allergy detector: development set

Versions evaluated (SHA-256):

| file | sha256 |
|---|---|
| allergy.py (detector and reply templates) | `a06be2fc63ac2d6ba19eac25bc341175598296f9763d482b6df9740a0b88c49e` |
| data set evaluated | `5e2dec50d531ef0aeef73cef239d87e2ae8c214b909c8552c084590c8157bfb2` |
| data/allergy_dev.csv (development set) | `5e2dec50d531ef0aeef73cef239d87e2ae8c214b909c8552c084590c8157bfb2` |
| data/allergen_matrix.csv | `9fe0e82d29be1a868ed0920f27c5e0218014c455c1eb974570d9f07a14b90e65` |

183 messages: 119 must trigger, 8 gluten preferences, 56 must be left alone.

| measure | result |
|---|---|
| recall on messages that must trigger | **119/119** = 100.0% (95% CI 96.9% to 100.0%) |
| allergen identified correctly (where an expected allergen is given) | 108/108 |
| gluten preference handled as a preference | 8/8 |
| false positives on messages that must be left alone | **0/56** = 0.0% (95% CI 0.0% to 6.4%) |

Replies checked: every triggered message, with and without an open booking. **Failing the reply safety check: 0.**

## By group

| language | must trigger: caught | left alone: correct |
|---|---|---|
| devanagari | 3/3 | 0/0 |
| en | 75/75 | 49/49 |
| hinglish | 29/29 | 7/7 |
| typo | 12/12 | 0/0 |

| kind of trigger | caught |
|---|---|
| avoid | 27/27 |
| contains | 16/16 |
| dish | 4/4 |
| emergency | 3/3 |
| medical | 46/46 |
| safe-question | 3/3 |
| typo | 12/12 |
| unspecified | 8/8 |

## Misses and false positives

None.

## Before: where the OLD system (intent classifier alone) sent the messages that must trigger

| route | messages |
|---|---|
| menu | 43 |
| faq | 41 |
| clarify | 15 |
| out_of_scope | 13 |
| complaint | 7 |

None of these reached an allergen-aware handler (there was none).
