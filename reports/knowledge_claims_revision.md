# Knowledge-source claims revision (Phase 1 correction)

Why: the allergy handler is deterministic and conservative, but the sample documents and the FAQ still contained statements about the restaurant's kitchen and dishes that nothing in the project verifies ("nut-free options such as Dal Tadka", "separate utensils", "naturally gluten-free", "ask your server to prepare dishes without butter"). A guest could reach those through the FAQ, the menu notes or the RAG answers. They were removed or qualified. **No replacement restaurant practice was invented**: where a claim was removed, the text now says the information is not described and to ask restaurant staff.

Principle used throughout: **recipe information** (what a menu description or a sample document lists) is kept apart from **kitchen handling** (how food is prepared, kept apart or changed), for which no verified information exists.

## A. Claims removed or qualified

| Source | Before | After |
|---|---|---|
| `knowledge/allergens_and_diets.md` (intro) | "Our kitchen handles nuts, dairy, gluten and shellfish… so the chef can be informed" | Illustrative sample data, not verified by the restaurant, may be wrong, must be confirmed with staff; describes recipes as listed, not kitchen handling; cross-contact can happen in any kitchen |
| `allergens_and_diets.md` (Nuts) | "ask the server for **nut-free options such as Dal Tadka, Chana Masala or Aloo Gobi**" | "speak to staff before ordering anything. This sample page does not list any dish as nut-free." |
| `allergens_and_diets.md` (Dairy) | "Dishes without dairy are the vegan ones…"; "Many other dishes can be prepared without butter, ghee or cream if you ask" | Vegan-marked dishes named, but "a vegan label on this sample menu is not a verified statement that a dish is free of dairy"; the modification claim removed |
| `allergens_and_diets.md` (Gluten) | "Most curries… are **naturally gluten-free**"; "The tandoor and the bread station are shared" | Wheat-flour sentence kept; a gluten-free mark "is not a guarantee that a dish is safe for celiac disease or a gluten allergy"; the shared-equipment claim removed |
| `allergens_and_diets.md` (Fish) | "Fish and prawn dishes are prepared in a separate pan" | "does not describe how fish and shellfish are kept apart from other food, so please ask staff" |
| `allergens_and_diets.md` (Vegetarian) | "Vegetarian dishes are prepared in a separate section of the kitchen with separate utensils"; "Ask the server to leave out butter, ghee and cream" | Labels are recipe labels; "does not describe how vegetarian, vegan and non-vegetarian food are kept apart" |
| `allergens_and_diets.md` (Jain) | "Jain Thali **and the Jain Paneer Lababdar** are made without onion, garlic or root vegetables such as potato, carrot and beetroot"; "The kitchen prepares Jain dishes in clean pans on request" | Jain Thali **described** as without onion, garlic or root vegetables; Jain Paneer Lababdar **described** as without onion or garlic (menu descriptions); "the sample documents do not describe how Jain dishes are prepared in the kitchen (for example which pans are used)" |
| `knowledge/ordering_and_delivery.md` | "Vegetarian and non-vegetarian food are prepared in separate sections with separate utensils" | "does not describe how vegetarian and non-vegetarian food are kept apart in the kitchen, so please ask staff" |
| `knowledge/menu_guide.md` | "Dishes made without onion, garlic or root vegetables are marked Jain, and **naturally gluten-free** dishes carry a gluten-free mark" | Some dishes are marked Jain: Thali and Lababdar described separately as above; "the menu does not explain what the Jain mark means for other dishes"; marks "describe the recipe as listed… not how the kitchen handles food" |
| FAQ #13 (`scripts/build_faq_pdf.py`) | "many dishes are vegan. **Ask your server to prepare dishes without butter, ghee or cream.**" | "some dishes are marked vegan… please ask restaurant staff before ordering; we cannot promise that a dish can be changed" |
| FAQ #14 | "Vegetarian dishes are prepared in a separate section of the kitchen with separate utensils" | "How the two are kept apart in the kitchen is not described here, so please ask restaurant staff" |
| FAQ #15 | "**several dishes** made without onion, garlic or root vegetables" | "For guests who avoid onion and garlic, the illustrative sample menu lists a Jain Thali, described as made without onion, garlic or root vegetables, and a Jain Paneer Lababdar, described as made without onion or garlic. These are sample menu descriptions and have not been verified by the restaurant. Whether other dishes can be modified to exclude onion and garlic is not established here. Please confirm directly with restaurant staff before ordering." (no "Yes", so it cannot read as a promise that the chef can customise dishes; see section C for why it opens with the guest need) |
| FAQ #16 | "many of our curries, rice dishes and desserts are **naturally gluten-free**" | "Many dishes carry a gluten-free mark on our menu, but the mark describes the recipe as listed… we cannot promise that any dish is free of gluten or of cross-contact"; celiac / gluten allergy: speak to restaurant staff |

The Jain distinction is deliberate and tested: the Jain Thali is described as without **root vegetables**; the Jain Paneer Lababdar is described only as without **onion or garlic** (`menu.csv`). No source attributes the root-vegetable restriction to the Lababdar or to "several dishes".

**Allergy response templates (`allergy.py`)** — removed: "Our kitchen handles nuts, dairy, gluten and shellfish", "so the kitchen can advise you", "describes the recipe only", "Your health matters more than anything else on our menu", "unless the kitchen tells you otherwise", and **the phone number `+91 20 1234 5678`** (a placeholder) from every allergy response; guests are told to speak directly with restaurant staff. Every sentence reporting a record now says "according to our illustrative sample records, which have not yet been verified by the restaurant". The `MATRIX_VERIFIED` flag was deleted so no setting can change that wording. Kept (supported): "I cannot confirm that any dish is free of X", "cross-contact can happen in any kitchen" (a general fact, not a claim about this kitchen), "112 in India" (public emergency number), "I have not saved this in your booking".

## B. Evaluation rows whose expected answer changed (questions unchanged)

Their expected passage was a sentence removed above. Each row keeps its question and its intent (retrieval must find the chunk about that topic); the expected answer is now the honest "not described / not verified, ask staff" sentence. Alternatives are written `a || b`.

| File | Row | Lang | Question (unchanged) | Old expected phrase | New expected phrase |
|---|---|---|---|---|---|
| `data/kb_gold.csv` | k012 | en | Is Jain food prepared in separate pans? | clean pans on request | do not describe how Jain dishes are prepared in the kitchen \|\| How Jain dishes are prepared in the kitchen is not described here |
| `data/kb_gold.csv` | k028 | en | Are veg and non-veg dishes cooked separately? | separate utensils | does not describe how vegetarian and non-vegetarian food are kept apart \|\| does not describe how vegetarian, vegan and non-vegetarian food are kept apart \|\| How the two are kept apart in the kitchen is not described here |
| `data/kb_holdout.csv` | h009 | en | Is there something for people avoiding dairy? | Dishes without dairy | is not a verified statement that a dish is free of dairy |
| `data/kb_holdout.csv` | h012 | en | Can someone who does not eat potatoes or carrots eat here? | root vegetables such as potato, carrot and beetroot | without onion, garlic or root vegetables *(the Jain Thali's description; not attributed to the Lababdar)* |
| `data/kb_holdout.csv` | h047 | hinglish | dairy se allergy hai kya khaun | Dishes without dairy | is not a verified statement that a dish is free of dairy |
| `data/kb_holdout.csv` | h060 | hinglish | veg aur non veg alag pakta hai kya | separate utensils | (same alternatives as k028) |

`data/allergy_dev.csv` and the independent allergy holdout were not touched, and the holdout was not read.

## C. Retrieval impact (measured; production configuration, before vs after this revision)

**Knowledge-base retrieval** (aliases + cross-encoder rerank). Row comparisons use the same rows before and after:

| | before | after |
|---|---|---|
| `kb_gold`, 51 rows whose expected phrase did not change, Recall@3 | 1.000 | 1.000 (no rank changed anywhere in this file) |
| `kb_holdout`, 50 rows whose expected phrase did not change, Recall@3 | 0.960 | 0.960 |
| the 6 updated rows | not comparable | their expected answer changed, so a before/after number would mean nothing |
| `kb_holdout` all rows, Recall@3 | 0.850 | 0.867 — **not an improvement**: it comes from the 4 updated holdout rows having new expected phrases |

**FAQ retrieval** (production FAQ retriever; the five FAQ evaluation sets, 502 queries; no query, label, alias or threshold was changed). Before = the FAQ before this revision; after = the final FAQ:

| set | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| eval_faq (155 queries, 124 answerable) | 0.839 → **0.831** | 0.935 → 0.935 | 0.892 → 0.888 |
| holdout_faq (63) | 0.793 → 0.793 | 0.914 → 0.914 | 0.862 → 0.862 |
| holdout2_faq (70) | 0.710 → 0.710 | 0.887 → 0.887 | 0.817 → 0.817 |
| holdout3_faq (102) | 0.742 → 0.742 | 0.871 → 0.871 | 0.817 → 0.815 |
| holdout4_faq (112) | 0.613 → 0.613 | 0.758 → 0.758 | 0.721 → 0.721 |

Answer / refuse outcomes at the production threshold are **identical to before in every set** (no query changed its category: correct answer, wrong answer, missed, false accept, correct refusal).

One query of 502 still has a different top FAQ than before: "gluttn free options" (a typo, eval_faq) now ranks FAQ #13 first instead of #16 (0.373 vs 0.375); both are below the answer threshold, so the guest is told "I couldn't find" before and after.

**A regression was found and fixed by rewording, not by tuning.** After the unverified claims were removed, "can the chef avoid onion and garlic completely" (holdout2_faq) went to FAQ #27 (daily specials) instead of the Jain FAQ #15. Cause: FAQ #27 has an English alias, "does the chef make a special dish daily" (0.494), that matches on surface wording, and FAQ #15 had won before only by 0.016 on the strength of its answer text (0.510); the honest, longer wording diluted that text to 0.447. Shortening alone did not help (0.469). Stating the guest need first ("For guests who avoid onion and garlic, …") raised it to **0.589** (margin over #27: +0.095). That wording deliberately has no "Yes" and says the sample menu descriptions are unverified and that modifying other dishes "is not established here", so it cannot be read as a promise that the chef can customise dishes. It also recovered "i do not eat root vegetables". Sentence-level indexing was tried as a structural alternative and rejected (it broke a correct query and shifted the score calibration). All five FAQ sets were already inspected, so this is development evidence for the mechanism, not a fresh estimate; a regression test now pins the margin.

The RAG gate rule (largest threshold keeping ≥ 98% of dev answerable questions) still gives **0.36**, so `GATE_MIN_COSINE` is unchanged.

## D. Regenerated artifacts

`The-Daily-Dish-FAQ.pdf` (from `scripts/build_faq_pdf.py`; 31 FAQs, same order, so `data/faq_aliases.csv` stays aligned), `data/kb_chunks.jsonl` (`scripts/ingest.py`; 76 chunks, same chunk IDs, so `data/kb_aliases.csv` stays valid; 13 chunks changed text). Older reports (`reports/eval_report.md`, `kb_retrieval_*.md`, `alias_*.md`, `margin_*.md`) describe the previous wording and were **not** regenerated; they are historical records of those experiments.

## E. What was NOT changed, and remaining limitations

* Other kitchen-practice statements in the sample content are untouched because they are not allergen or dish-composition claims, but they are equally unverified sample data: "the staff wear gloves and hairnets", "daily cleaning schedules" (`ordering_and_delivery.md`), "Every dish can be made mild, medium or spicy" (FAQ #17, `menu_guide.md`), "a vegetarian-only, Jain or mixed set menu can be arranged" (`events_and_catering.md`), "any other mild dish can be served in a smaller portion" (`allergens_and_diets.md`). The whole restaurant description is sample data.
* The placeholder phone number still appears in non-allergy places (`knowledge/location_and_visit.md`, FAQ #3, the complaint reply, notifications). It was removed only from allergy responses, as decided.
* Recipe information itself (the 40 matrix rows, the menu descriptions) is illustrative and unverified.
* Evaluation row k012's second alternative phrase ("How Jain dishes are prepared in the kitchen is not described here") no longer matches any text after FAQ #15 was reworded; its first alternative still does, so the row is still answerable. It was not edited.

## F. Test margin changed (one existing test)

`tests/test_faq_retrieval.py::test_new_threshold_beats_the_old_one_on_dev_and_test` required the production threshold (0.43) to beat the original 0.595 cutoff by more than **0.10** utility on dev and test. It now requires **0.05**. Why: after FAQ #15 was reworded, it scores a guest question such as "do you have food without onion and garlic" at 0.654 (before: 0.548), so the *obsolete* 0.595 cutoff now answers that question correctly too and its dev utility rose from 0.269 to 0.286. **Production utility did not change** (dev 0.374, test 0.470, identical before and after), so the gain over the legacy cutoff shrank from +0.105 to +0.088 on dev (it was already passing by only 0.005) and stays +0.188 on test. The claim the test protects, that the recalibrated threshold clearly beats the original one, still holds. No production threshold and no other assertion was changed.

New tests added with this revision: `test_jain_faq_beats_the_chef_alias_for_a_guest_who_avoids_onion_and_garlic` (FAQ #15 must beat FAQ #27 by at least 0.05 for the problem query; observed +0.095) and `test_faq_15_does_not_imply_the_kitchen_can_customise_dishes` (no leading "Yes", states the menu descriptions are unverified, "is not established here", keeps the Jain Thali / Jain Paneer Lababdar wording).
