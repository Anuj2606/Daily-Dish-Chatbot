# Sample-data disclosure and unsupported-claims audit

Status: implemented, awaiting review (not committed). Scope decided by the project owner: banner once per session AND a footer on every FAQ / generated answer; no placeholder phone or address in any guest-facing response (configuration only for verified details); remove or rewrite every unsupported restaurant, kitchen, sourcing, ingredient, hygiene and policy claim; never invent replacements; allergy logic untouched.

## The rule used

A statement about the restaurant is kept only if something **in this repository states it as data or enforces it in code**:

| supported by | examples kept |
|---|---|
| `reservation.py` CONFIG | lunch 12:00-3:30 PM and dinner 7:00-11:00 PM, last table 30 min before closing, 1-12 guests per chat booking, up to 60 days ahead, same-day needs 60 min notice, change/cancel until 2 hours before |
| `menu.csv` | dishes, categories, prices, diet / spice / gluten-free / Jain marks, the Kids section, the dish descriptions |
| `data/allergen_matrix.csv` | only rows whose evidence phrase is in a document |

Anything else (even if plausible) is removed, or rewritten into an honest "the sample records do not state this; please ask the restaurant". Everything that remains is still sample data and still unverified: the banner and footer say so.

## What was inspected

All 7 `knowledge/*.md` pages, `menu.csv`, the FAQ source (`scripts/build_faq_pdf.py`) and `The-Daily-Dish-FAQ.pdf`, `data/kb_chunks.jsonl`, `canned_replies.py`, `reservation.py`, `booking_management.py`, `notifications.py`, `rag_answer.py`, `app.py`, `allergy.py`, `data/allergen_matrix.csv`, README and `docs/`.

## Placeholder phone and address

| where | before | after |
|---|---|---|
| `canned_replies.py` `RESTAURANT_PHONE` | `+91 20 1234 5678` | `""` unless the operator sets `DAILY_DISH_PHONE` to a verified number; `CALL_US` / `CALL_MANAGER` read "contact the restaurant directly" otherwise |
| complaint reply, booking cancel / too-late / locked / database-down replies, RAG refusal | printed the number | use `CALL_US` |
| SMS / WhatsApp templates (`notifications.py`) | "call +91 20 ..." | "call the restaurant" (number only if configured) |
| `knowledge/location_and_visit.md`, `ordering_and_delivery.md`, `events_and_catering.md` | number and "123 Culinary Avenue, Foodie Nagar, Pune 411001" | removed; "no verified address or phone number" |
| FAQ source (#2 address, #3 phone, #6 how to book) and PDF | number, address | removed |
| allergy replies | already none (Phase 1) | unchanged |

The retired number survives in one place only: `RETIRED_PLACEHOLDER_PHONE` in `canned_replies.py`, so tests can assert it never appears. No address configuration was added (there is no verified address to configure).

## Claims removed or rewritten

| source | removed / rewritten |
|---|---|
| `about_us.md` | gravies made fresh each morning, small batches, spices ground in house, tandoor lit before service, head chef, vegetables from local markets, paneer from a Pune dairy, fish delivered fresh on the day, refined oil and ghee, mustard oil in a few dishes, festival menus (satvik, Diwali thali, Eid thali), "family restaurant", "we do not serve alcohol", Pune |
| `location_and_visit.md` | address, phone, "main road, close to the central market", auto-rickshaw drop-off, complimentary valet parking and rush hours, street parking, AC dining room and garden courtyard, rain rule, table sizes, "fully wheelchair accessible", ramp, accessible restroom, Wi-Fi, high chairs, restrooms, "no separate bar". Kept: hours and booking windows |
| `ordering_and_delivery.md` | takeaway by phone and its timing, Swiggy / Zomato, "no own delivery", sealed microwave-safe packaging, "manager will call you back", daily cleaning schedules, gloves and hairnets. Kept: complaints typed here are saved for the manager |
| `policies.md` | booking by phone / website, 15-minute hold, repeated-no-show rule, no-booking-fee / no-advance-payment, "no charge for cancelling", cake fee Rs. 500, GST 5 percent, no service charge, UPI / card / cash, GST invoice, gift vouchers (6 months), high chairs, pets and trained service animals, smoking, photography, smart-casual dress code. Kept: the CONFIG booking and cancel rules |
| `events_and_catering.md` | event types, coordinator, set-menu contents, corporate lunches, 20+ guest catering, 48 hours notice, hot sealed packing, delivery, decor, cake fee, phone. Kept: 12-guest limit for a chat booking |
| `menu_guide.md` | portion sizes and the "table of four" order, "mild suitable for children and older guests", "can be made milder or spicier", signature dishes and "about 25 minutes", "baked fresh ... never pre-cooked", Daily Dish Special thali, Express Lunch Thali (not on the menu), "Gajar Ka Halwa in winter", "prices exclude GST", "mocktails are available" |
| `allergens_and_diets.md` | one sentence ("any other mild dish can be served in a smaller portion") |
| `menu.csv` descriptions | "fresh", "freshly", "overnight", "seasonal", "ripe Alphonso" removed from 10 descriptions (dish names such as Fresh Lime Soda are unchanged) |
| FAQ (31 questions, unchanged order and wording) | 30 of 31 answers rewritten, to supported facts only or to "not stated" (the Jain and gluten-free answers keep their Phase 1 wording) |
| booking flow (`reservation.py`) | "we'll hold your table for 15 minutes" removed; "events coordinator" -> "the restaurant"; the special-request prompt no longer lists high chair / wheelchair access / outdoor seating as if available |
| `data/allergen_matrix.csv` | row Amritsari Fish Fry / mustard deleted: its only evidence was the removed "mustard oil" sentence |
| `canned_replies.py` capabilities line | "timings, parking, delivery, payments, events" -> hours, booking rules, menu |
| `app.py` header and suggested question | "delivery" removed; "Do you offer home delivery?" -> "How far ahead can I book a table?" |

## Disclosure

* **Banner** (`st.info`, `Got it` button): shown at the top until dismissed, once per session.
* **Footer** `🔖 Sample data: this answer comes from illustrative sample documents that the restaurant has not verified. Please confirm important details with the restaurant.` on every FAQ answer (including a tapped "did you mean" option) and every generated (RAG) answer that answered or fell back. Not on refusals, smalltalk, booking, or allergy replies (the allergy replies carry their own sample wording).
* There is deliberately **no setting** that hides either: only reviewed code can change them once content is verified.

## Retrieval and evaluation (rerun after the change)

Commands: `python scripts/run_eval.py`, `python scripts/experiment_retrieval.py`, `python scripts/experiment_retrieval.py --final`, plus a scratch run of the production retriever (aliases + cross-encoder rerank). The four regenerated historical reports were restored (they describe the pre-audit text); the new numbers are here.

**FAQ retrieval, production config (MiniLM, Q+A text + aliases, cosine >= 0.43, unchanged):**

| split | measure | before | after |
|---|---|---|---|
| dev | Hit@1 / MRR / AUROC / utility | 0.84 / 0.90 / 0.87 / 0.374 | 0.84 / 0.89 / 0.86 / 0.341 |
| test | Hit@1 / Hit@3 / MRR / AUROC / utility | 0.84 / 0.92 / 0.88 / 0.88 / 0.470 | 0.84 / 0.90 / 0.88 / 0.86 / 0.479 |
| test | correct / wrong / missed / false-accept / correct-refusal | 49 / 7 / 6 / 4 / 11 | 49 / 6 / 7 / 4 / 11 |

Every other FAQ test (margin policy, gate, three fresh holdouts) still passes with unchanged thresholds.

**Knowledge-base retrieval, production (aliases + rerank):**

| set | Recall@3 before | after | MRR before | after |
|---|---|---|---|---|
| dev (`kb_gold.csv`, 54 answerable) | 0.98 | 0.87 | 0.93 | 0.75 |
| holdout (`kb_holdout.csv`, 60 answerable) | 0.85 | 0.83 | 0.74 | 0.71 |

Experiment script, rerun on the new text: holdout baseline A 0.67 -> B 0.85 Recall@3 (Hinglish 0.43 -> 0.67), all 5 ship criteria pass for B. On dev the pre-registered selection rule now picks **B (aliases only, dev Recall@3 0.91)** over the shipped **E (aliases + rerank, 0.87)**. Production was **not** changed; that is a decision for you.

**Evaluation data changed.** 41 of 64 rows of `kb_gold.csv` and 43 of 69 rows of `kb_holdout.csv` asked about a fact that no longer exists. Their expected phrase was mechanically moved to the "not stated" sentence of the section that used to hold the fact (by section, with a handful of manual overrides where the automatic pick was the wrong sentence; none was chosen by looking at retrieval results). `kb_aliases.csv`, `faq_aliases.csv`, thresholds and models are unchanged. Because the holdout rows were edited, **the holdout is a regression floor, not an independent test**.

## Open decision: FAQ threshold drift alarm

`tests/test_faq_retrieval.py::test_app_threshold_matches_what_the_harness_chooses_on_dev` fails by design: its docstring says it fails when the FAQ text changes so you re-run `scripts/run_eval.py`. Re-run result: the dev-optimal threshold moved from 0.43 to **0.303** (tolerance 0.03), but dev utility is flat (0.341 at 0.43 vs 0.385 at 0.303) and on the test split the current 0.43 is **better** (0.479 vs 0.426). I did not change the threshold and did not weaken the test. Options: (a) keep 0.43 and update the alarm with a documented reason; (b) recalibrate to 0.303 per the dev-only protocol (this lowers test utility). Recommended: (a), then re-check after the real restaurant content replaces the sample.

## Remaining limitations

* Many answers are now "the sample records do not state this". That is the honest outcome of "never invent", and it makes the demo less impressive until a restaurant supplies verified facts.
* The menu, prices, hours and booking rules are still sample data (the banner says so). Menu wording such as "soft", "velvety", "traditional" is marketing text, not audited as a claim.
* Without `DAILY_DISH_PHONE`, guests are told to "contact the restaurant directly" with no way to do so from the chat.
* The intent-classifier training data and evaluation questions mention topics (parking, UPI) as *questions*; they were not changed.
* Pre-audit wording survives in historical reports (`reports/*.md`) and git history by design.
* The two evaluation changes above (rewritten gold rows, an edited holdout, a production system that dev no longer picks) mean the earlier retrieval claims in the README are historical.
