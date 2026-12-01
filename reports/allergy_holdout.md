<!-- DIAGNOSTIC NOTE (added after the run; everything below the line is the unchanged generated report) -->
> **Diagnostic only.** This is the one measured run of the independent holdout against the Phase 1 detector (76.0% recall). After the error analysis (`reports/allergy_error_analysis.md`) rules R1-R7 were added, so this set is no longer an independent test. It was not rerun after those changes and must not be tuned against. The versions in the table below are the evaluated (Phase 1) versions.
<!-- END NOTE -->

---

# Allergy detector: fresh holdout

Versions evaluated (SHA-256):

| file | sha256 |
|---|---|
| allergy.py (detector and reply templates) | `a06be2fc63ac2d6ba19eac25bc341175598296f9763d482b6df9740a0b88c49e` |
| data set evaluated | `63c26d61e8fcbb6cfc32b6dc7a3e10a5adcb99dcc4be84e3d446a835d2c96d66` |
| data/allergy_dev.csv (development set) | `5e2dec50d531ef0aeef73cef239d87e2ae8c214b909c8552c084590c8157bfb2` |
| data/allergen_matrix.csv | `9fe0e82d29be1a868ed0920f27c5e0218014c455c1eb974570d9f07a14b90e65` |

40 messages: 25 must trigger, 5 gluten preferences, 10 must be left alone.

| measure | result |
|---|---|
| recall on messages that must trigger | **19/25** = 76.0% (95% CI 56.6% to 88.5%) |
| allergen identified correctly (where an expected allergen is given) | 24/25 |
| gluten preference handled as a preference | 4/5 |
| false positives on messages that must be left alone | **0/10** = 0.0% (95% CI 0.0% to 27.8%) |

Replies checked: every triggered message, with and without an open booking. **Failing the reply safety check: 0.**

## By group

| language | must trigger: caught | left alone: correct |
|---|---|---|
| devanagari | 2/3 | 1/1 |
| en | 9/12 | 7/7 |
| hinglish | 5/6 | 2/2 |
| typo | 3/4 | 0/0 |

| kind of trigger | caught |
|---|---|
| avoid | 2/4 |
| medical | 17/21 |

## Misses and false positives

| id | expected | message | found |
|---|---|---|---|
| H002 | trigger peanuts | My lips swell when I have peanuts. Could any menu item contain them? | triggered=False  peanuts pref=False |
| H005 | trigger shellfish | I get an itchy mouth from prawns. Are they used in any dishes? | triggered=False  shellfish pref=False |
| H011 | trigger tree_nuts | I was told to avoid all tree nuts. Does the menu mention almonds or cashews? | triggered=False  tree_nuts pref=False |
| H016 | trigger gluten | Mujhe gluten avoid karna hai, wheat kisi dish mein use hota hai kya? | triggered=False  gluten pref=False |
| H020 | trigger peanuts | मूंगफली खाने से मुझे रिएक्शन होता है। क्या इसमें मूंगफली है? | triggered=False  peanuts pref=False |
| H025 | trigger gluten | Wheatt makes me ill. Can you check the ingredients? | triggered=False   pref=False |
| H029 | pref  | मेन्यू में ग्लूटेन-फ्री विकल्प कौन से हैं? | triggered=False   pref=False |
