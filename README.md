# 🍽️ Daily Dish AI Chatbot

🔗 **Live Demo:** https://daily-dish-chatbot-alxehdxvrvkgwvrghncxfb.streamlit.app/

## 📌 Overview

A customer-support chatbot for an Indian restaurant (English + Hinglish) that answers FAQs, searches the menu, takes and manages table bookings, and sends SMS / WhatsApp confirmations. The focus of the project is **measured quality**: every model decision (retrieval, thresholds, routing) was chosen on a development set and checked on data it had never seen, including the checks that failed.

| Capability | How |
|---|---|
| FAQ answering | Sentence embeddings (MiniLM) + vector search over FAQ text and Hinglish aliases; refuses or asks "did you mean…?" when unsure |
| Intent routing | TF-IDF + logistic regression, 6 intents, confidence threshold chosen with a cost model |
| Menu search | Filters parsed from natural language (`veg starters under ₹250`, `jain options`) + semantic ranking |
| Bookings | Slot-filling conversation, capacity and opening-hours rules, cancel / modify with identity check and audit trail |
| Storage | SQLAlchemy: SQLite locally, Postgres in production; race-safe capacity checks |
| Notifications | Transactional outbox, retries, reminders, Twilio SMS / WhatsApp adapter |
| Quality | 577 automated tests (SQLite + Postgres), CI on GitHub Actions, evaluation harness with bootstrap confidence intervals |

> **Is this RAG?** It implements the *retrieval* half of Retrieval-Augmented Generation (embeddings, vector search, calibrated thresholds, evaluation). Replies are curated FAQ text, not LLM-written, so it is best described as **retrieval-based question answering**. An optional LLM step (`answer_verifier.py`) re-ranks the retrieved candidates; it is built but not yet measured (see below). Grounded answer *generation* is listed under future work.

## 📊 Results at a glance (all from the reports in `reports/`)

| What | Result | Where |
|---|---|---|
| FAQ retrieval, test split (n=62 answerable) | Hit@1 **0.84** (95% CI 0.74–0.92) | `reports/eval_report.md` |
| Answer-or-refuse utility per query, test | 0.05 → **0.47** after recalibrating the similarity threshold | `reports/eval_report.md` |
| Hinglish questions, fresh holdout | Hit@1 **0.14 → 0.77** after adding alias phrasings | `reports/alias_holdout.md` |
| Intent classifier, held-out test (n=150) | macro-F1 **0.87** vs 0.33 for the old regex router | `reports/intent_report.md` |
| FAQ questions sent to a dead end, fresh holdout | **36% → 16%** | `reports/routing_holdout.md` |
| Confidently wrong answers with "did you mean", fresh holdout | **36 → 15** | `reports/margin_holdout.md` |

Two of the pre-registered holdout checks **failed by a single query** (false-accepts 3/8 → 4/8; clarify rate 35.3% vs a 35% cap). They are reported as failures, not re-defined to pass.

## 🏗️ Architecture

```text
user message
   │
   ├─ booking in progress / manage-booking request? ──► reservation.py · booking_management.py ──► storage.py (DB) ──► outbox ──► notifications.py ──► SMS / WhatsApp
   │
   ▼
intent classifier (TF-IDF + LR) ── unsure ──► "could you clarify?"
   │
   ├─ menu ───────► menu_search.py (filter parser + semantic ranking)
   ├─ faq ────────► faq_retrieval.py (embeddings + aliases) ─► answer │ "did you mean…?" │ refuse
   │                                      └─ optional LLM verifier (off by default)
   ├─ complaint ──► stored for a manager
   └─ smalltalk / out of scope ──► canned replies with next-step buttons
```

---

## 📏 Evaluation harness

Retrieval quality is measured, not eyeballed. Run `python scripts/run_eval.py` → `reports/eval_report.md`.

* `data/eval_faq.csv`: 155 hand-labelled queries (exact / paraphrase / Hinglish / typo / unanswerable / off-topic), split **dev** (choose settings) and **test** (report)
* Compares TF-IDF, BM25, three embedding models, hybrids and RRF, with bootstrap 95% confidence intervals and paired comparisons
* Measures the "I don't know" decision (threshold chosen on dev, applied to test) and an **end-to-end** number: intent router + FAQ search together
* Also scores menu filter parsing (45 cases) and semantic menu ranking (28 queries)
* `tests/` turns the findings into regression gates (quality floors, and "the app's threshold still matches what the harness chooses")

Biggest findings so far: the original `L2 ≤ 0.9` threshold refused ~70% of valid questions (fixed: cosine ≥ 0.43, test utility 0.05 → 0.31); end-to-end success is 0.65 because the intent router sends ~15% of FAQ paraphrases to dead ends.

---

## 🔎 LLM answer verification (built, NOT yet measured)

Retrieval finds FAQs that are *about* the topic, not FAQs that *answer* the question ("can i rent the terrace for a wedding reception" → outdoor seating). `answer_verifier.py` lets Claude read the question and the top 3 FAQs and pick the one whose answer actually addresses it, or "none".

* **Off by default.** Enable with `DAILY_DISH_VERIFY=1` and `ANTHROPIC_API_KEY`. When on, each FAQ question the retrieval step would answer is sent to the Claude API with the candidate FAQ text (no booking details, names or phone numbers go through this path)
* Never breaks the bot: API errors, refusals, truncated or malformed output fall back to today's retrieval-only decision (tested with a fake client, no API calls)
* Verdicts are cached on disk (`.cache/verifier/`), so an evaluation costs one call per distinct question, ever
* **No results yet.** `python scripts/eval_verifier.py --dev` (compare policies) then `VERIFIER_FLOOR=V43 python scripts/eval_verifier.py --final` (one run on the fresh `data/holdout4_faq.csv`, pass/fail criteria are written in the script) need your own API key, roughly a few dollars on Opus 5.5 (set `--model claude-haiku-5-5` to try a cheaper, faster model)
* Latency: one extra model call per answered question; measured numbers come with the evaluation

---

## 🤔 "Did you mean...?" (margin policy)

When the best FAQ match is only slightly better than the runner-up (margin below 0.06), the bot shows the top 3 FAQs as buttons instead of one confident answer. Tapping one gives that answer directly; unanswered prompts expire when you ask something new.

* The margin separated correct from wrong answers better than the raw score on the pooled development sets (AUROC 0.77 vs 0.61), but **not** on the fresh holdout (0.69 vs 0.74): it catches confusions between FAQs, the score catches unanswerable questions. They are complementary
* Fresh holdout (62 answerable + 40 unanswerable questions, `reports/margin_holdout.md`): utility per query 0.07 → 0.23 (95% CI of the gain +0.07 to +0.26); confidently wrong answers 36 → 15; right FAQ among the options 75%
* **That check failed one of five pre-registered criteria**: the bot asks on 35.3% of questions against a 35% cap (one question over). The cutoff is a product judgement ("ask at most ~30% of the time"), see `reports/margin_experiment.md` for how it was chosen and what changed along the way
* Known limit: unanswerable questions that match one FAQ strongly ("can i rent the terrace for a wedding reception" → outdoor seating) are still answered confidently. Fixing that needs something that reads the answer and checks it addresses the question
* Experiment: `python scripts/experiment_margin.py`; final check: `python scripts/holdout_margin.py`

---

## 🗣️ Hinglish aliases for FAQ search

Each FAQ is indexed with its question+answer text **plus 5 alias phrasings** (mostly Hinglish, plus English paraphrases) from `data/faq_aliases.csv`; a FAQ scores as its best-matching text (`MaxPoolRetriever`, built by `build_faq_retriever`, the same code the app and the evaluation use).

* Fresh holdout (62 FAQ questions, 22 Hinglish): Hinglish Hit@1 **0.14 → 0.77**, overall **0.48 → 0.71** (`reports/alias_holdout.md`)
* **That check failed one of six pre-registered criteria**: false accepts on unanswerable questions went 3/8 → 4/8 (a single query at the threshold edge; n=8 cannot resolve the 0.10 margin). Details and the other five passes are in the report
* Known weakness: wrong answers can still score high (e.g. a parking question matched the *location* FAQ). The margin between the top two matches is a much better trust signal than the raw score (48% vs 92% correct), the next thing to try
* Add real logged questions to `data/faq_aliases.csv` (keep the same number per FAQ; `tests/test_faq_aliases.py` guards against echoing evaluation queries)
* Experiment: `python scripts/experiment_aliases.py`; final check: `python scripts/holdout_aliases.py`

---

## 🧠 Intent classifier (trained model) and routing

Every message is classified into one of six intents: `faq`, `menu`, `booking`, `complaint`, `smalltalk`, `out_of_scope`.

* Model: TF-IDF (word + character n-grams, so Hinglish and typos work) + logistic regression
* Data: `data/intents_train.csv` + `data/intents_train_extra.csv` (457 messages: more FAQ phrasings plus hard negatives) and a separate `data/intents_test.csv` (150, never used for tuning); macro-F1 **0.87** vs 0.33 for the old regex router (`reports/intent_report.md`)
* If the model is unsure (confidence below a threshold chosen with a cost model) the bot asks the user to clarify instead of guessing
* **Retrieval override** (`routing.py`): if the classifier says "dead end" but the FAQ search matches strongly, trust the FAQ search. Currently **off** (it was on at 0.525; with the aliases it tripled dev hijacks)
* Retrain: `python scripts/train_intent.py` (`--no-extra` for the original data, `--embeddings` to compare sentence embeddings)
* If `models/intent_clf.joblib` is missing or incompatible, the app falls back to the old keyword rules
* The serialized classifier is tied to the scikit-learn version pinned in `requirements.txt`; retrain it after changing that version

**The dead-end fix** (`reports/routing_experiment.md`, `reports/routing_holdout.md`): FAQ questions sent to a dead end ("I can only help with...") dropped from 36% to 16% on a never-seen holdout (95% CI for the reduction +9 to +33 points). Most of the gain came from the extra training data; the override adds a small safety net. Lesson: adding data created a spurious feature ("restaurant" → FAQ), fixed with hard negatives; and the first metric turned out to be flawed, which was found by comparing per-query outcomes.

Re-run the experiments: `python scripts/experiment_routing.py`, `python scripts/holdout_routing.py`.

---

## 🍽️ Menu & FAQ content (Indian restaurant)

* `menu.csv`: 48 dishes with ₹ prices, Veg / Non-veg / Vegan labels, spice level, gluten-free and **Jain** flags
* Menu search understands `veg starters under ₹250`, `kuch teekha 400 se kam`, `jain options`, `biryani`, `naan`
* `The-Daily-Dish-FAQ.pdf` is generated from `scripts/build_faq_pdf.py`. Edit the FAQ text there, then run `pip install reportlab && python scripts/build_faq_pdf.py`
* **Everything about the restaurant is sample data and none of it is verified** (menu, prices, hours, booking rules). A sample-data banner is shown once per session and every FAQ / generated answer ends with a sample-data footer. The sample no longer states an address, a phone number or any kitchen, sourcing, hygiene, accessibility, payment, delivery or policy claim: those answers say "the sample records do not state this, please ask the restaurant" (`reports/sample_data_audit.md`)
* A phone number is shown to guests **only** if you set `DAILY_DISH_PHONE` to a number the restaurant has verified; otherwise replies say "contact the restaurant directly". Nothing in the project invents one. Add other verified details to `scripts/build_faq_pdf.py` and `knowledge/*.md` only after the restaurant confirms them
* `tests/test_faq_pdf.py` fails if the FAQ opening hours stop matching the booking rules in `reservation.py`

---

## 🗄️ Database

Bookings, feedback and complaints live in a database (`storage.py`, SQLAlchemy), not in CSV files.

* **Locally:** nothing to set up. A SQLite file `dailydish.db` is created next to the app (git-ignored)
* **Deployed:** set `DATABASE_URL` to an external Postgres, e.g. a free one from Neon or Supabase (`postgresql://user:pass@host:5432/dbname`). **Streamlit Cloud wipes the local disk on restart, so without this the bookings of a deployed app disappear.** On Streamlit Cloud put it under *Settings → Secrets* as `DATABASE_URL = "..."`
* Tables: `bookings` (current state), `booking_events` (one snapshot per change: the audit trail), `feedback`, `complaints`, `schema_version`. Migrations run automatically at start-up
* **Race-safe:** the capacity check and the insert share one transaction, serialised per date (SQLite `BEGIN IMMEDIATE`, Postgres advisory lock); changes carry a version, so two edits of one booking cannot overwrite each other. Tested with genuinely concurrent threads on both databases
* **If the database is down** the bot says bookings are temporarily unavailable (with the restaurant's phone number); the FAQ, menu and chat keep working
* **Move old CSV data in:** `python scripts/migrate_csv_to_db.py` (add `--dry-run` first; safe to run twice; the CSV files are never modified)
* Complaint messages are stored as typed so a manager can read them. They can contain personal details: decide a retention period before real use
* Tests: SQLite always; set `TEST_DATABASE_URL=postgresql://...` to run the same tests on Postgres too (CI does)
* **Backups are your job:** use your Postgres provider's backups. SQLite: copy `dailydish.db` while the app is stopped

---

## ✏️ Cancel or change a booking

Say *"cancel my booking"*, *"change my booking"*, *"booking cancel karna hai"* or *"time badalna hai"*.

* **Identity:** the mobile number it was booked with, plus the booking ID **or** the name on it. Wrong details get the same vague answer whichever part was wrong, and after 3 failed attempts in a session the bot asks the guest to phone the restaurant. **This is a speed bump, not real authentication** (anyone who knows a guest's number and name could act on their booking); an SMS/WhatsApp one-time code is the proper fix
* **Rules** (in `reservation.CONFIG`): changes only up to 2 hours before the booking; a changed slot passes the same hours / notice / capacity checks as a new booking, and the booking's own seats are not counted against itself; the slot is re-checked when the guest confirms
* **History:** nothing is overwritten. Every change bumps the booking's `version` and writes a snapshot to the `booking_events` table; a change made from a stale copy is rejected instead of silently overwriting someone else's
* "What is your cancellation policy?" gets a direct answer; ordinary messages ("I want to cancel my order", "change the spice level") do not start the flow
* The tests point `DATABASE_URL` at a temporary database, so they never touch real bookings
* Not covered yet: changing the name, phone or special requests; fees or refunds; notifying anyone (there is no SMS/WhatsApp)

---

## 🍛 Table Reservations (Indian restaurant style)

Type *"Book a table for 4 kal raat 8 baje"* and the bot fills the booking details from your message, asks only for what is missing, validates, and confirms.

* Understands Hinglish: `kal`, `parso`, `aaj`, `8 baje`, `raat / shaam / subah`
* Day-first dates (`5/12` = 5 December) and weekdays (`Saturday`, `next Friday`)
* Lunch + dinner service windows with a closed afternoon gap (suggests nearest times)
* Validates Indian mobile numbers (10 digits, starts with 6-9, `+91` allowed)
* Captures Jain / no onion-garlic, pure-veg, birthday, kitty party requests
* Capacity check, same-day notice, Indian Standard Time
* Saved in the database (see **Database** above): the capacity check and the save happen in one transaction, so two guests can never take the last seats
* Restaurant rules (hours, capacity, max party) live in `CONFIG` in `reservation.py`

Run the tests with `python -m pytest -q`.

---

## 📨 SMS / WhatsApp confirmations

When a guest books, changes or cancels, the bot can send them a message, and a reminder about 3 hours before the table.

**Off by default.** Nothing is queued or sent until you set `NOTIFY_PROVIDER`.

| `NOTIFY_PROVIDER` | What happens |
|---|---|
| unset | notifications off, chat behaves exactly as before |
| `log` | development: messages are queued and logged (phone numbers masked); nothing is sent and the bot never claims it was |
| `twilio` | real SMS / WhatsApp via Twilio. Needs `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, and `TWILIO_SMS_FROM` or `TWILIO_MESSAGING_SERVICE_SID` (and `TWILIO_WHATSAPP_FROM` for WhatsApp) |

**How it works (the transactional outbox pattern).** The messages are written to an `outbox` table *in the same database transaction* as the booking. A crash cannot lose a message, and a booking that fails (e.g. slot full) never sends one. A sender then delivers due messages:

- the chat app sends confirmations right away in a background thread;
- **reminders are future messages, and Streamlit has no scheduler**, so run `python scripts/send_notifications.py` regularly (`--loop 60` for a worker process, or cron). `.github/workflows/notify.yml` does this every 10 minutes on GitHub Actions once you add the secrets (it only runs from the default branch);
- temporary failures (network, 429, 5xx) are retried with a growing delay (2, 10, 30, 120 min, 5 attempts); permanent ones (invalid number) are not;
- messages are leased to one worker, so two workers never send the same message; a worker that dies mid-send is recovered after the lease expires;
- changing or cancelling a booking cancels its pending reminder.

The guest can say "no sms" / "mat bhejna" to opt out, or "whatsapp please" to choose WhatsApp.

**Abuse limit.** Anyone can type any phone number into a booking, so a number receives at most 6 messages per 24 hours; the rest are recorded as `suppressed`. The real fix is a one-time code before a number is trusted. That is **not built yet**.

**Before going live in India (not solved by code):**
- Transactional SMS needs a sender ID and message templates registered under TRAI's **DLT** rules, done with your SMS provider. The SMS texts are fixed templates with placeholders so they can be registered, and are plain ASCII, one segment each (an emoji would double the cost).
- WhatsApp outside a 24-hour customer window needs a Meta-approved template. Set `TWILIO_WA_TEMPLATE_CONFIRMATION`, `_MODIFIED`, `_CANCELLED`, `_REMINDER` to the approved Content SIDs; without them plain text is sent, which only works in Twilio's sandbox or inside the 24-hour window.

**Testing status.** The queue, retries, leasing, concurrency and the Twilio adapter are tested (Twilio against a local fake server, on SQLite and Postgres). A real message has **not** been sent to a real phone: that needs your Twilio account, so do a manual test with your own number first.

## 📚 Knowledge base for RAG (phases 1–3 of 7 built; faithfulness not yet measured)

Goal: turn this from "retrieve a canned FAQ answer" into real Retrieval-Augmented Generation. Phase 1 builds what the generator will later be allowed to read.

* `knowledge/*.md`: 7 documents (menu guide, allergens and diets, policies, location and visiting, events and catering, takeaway/delivery/complaints, about us) plus the 31 FAQ entries = **76 chunks, 8 sources**. All **sample data** (marked `sample: true`; a test fails if you remove the flag without thinking). A test also checks the documents agree with the booking rules (hours, party size, cancellation cut-off, cake fee, phone)
* `knowledge_base.py`: parse (front matter + `##` sections) → chunk → index. A section is split only when longer than 200 words, at sentence boundaries with overlap. Every chunk keeps its source and section for citations
* `python scripts/ingest.py` rebuilds `data/kb_chunks.jsonl` (committed, so you can read exactly what the model will see; a test fails if it is stale)
* **Chunking was measured, not guessed** (`reports/kb_chunking.md`, gold set `data/kb_gold.csv`: 64 questions, answer = a key phrase that must be in a retrieved chunk, so different chunkings compare fairly)
  * Packing sections into bigger chunks **hurts**: Recall@3 0.78 → 0.44 at 400 words (paired difference -0.33, 95% CI -0.52 to -0.15)
  * Keeping the documents' own sections works best. Splitting at 40 or 60 words made no measurable difference
  * "Title > Section" header in the embedding: the pre-registered rule picked **no header** because dev Recall@3 was 0.93 vs 0.81, but that is 3 questions, and on test the two are identical (0.78 vs 0.78). Treat it as a coin-flip decision until there is more data
  * Retrieval is weak on Hinglish questions about the new documents (Recall@3 0.58, n=12, vs 0.93 for English): the FAQ has aliases, the documents do not yet. That is the first thing phase 2 attacks
* **Caveats:** the gold set was written by the project author after reading the documents (biased), and both of its halves have now been looked at, so it cannot be used again for an unbiased final number. Phase 5 needs fresh questions written by other people
### Phase 2: better retrieval (`reports/kb_retrieval_dev.md`, `reports/kb_retrieval_final.md`)

* Added 135 Hinglish / paraphrase **aliases for the document chunks** (`data/kb_aliases.csv`, same idea as the FAQ aliases; a test guards against aliases that echo evaluation questions) and a **cross-encoder reranker**: fetch 10 candidates, a model that reads question and chunk together re-orders them, keep the top 3 (`RerankedRetriever`)
* Compared six systems on dev (aliases, tf-idf hybrid, BM25 fusion, rerank) with the selection rule and the ship criteria written down first; then ran **one check on a fresh holdout** (60 answerable questions, 21 Hinglish)
* Holdout, baseline → chosen (aliases + rerank): Recall@3 **0.72 → 0.85** (paired gain +0.13, 95% CI +0.03 to +0.23); Hinglish **0.33 → 0.76** (+0.43, CI +0.24 to +0.62); English 0.92 → 0.90 (within noise); cost about 55 ms per query. **All 5 pre-registered criteria passed**
* Dev looked better than the holdout (Recall@3 0.98 vs 0.85): the aliases were written by someone who had seen the dev questions. That gap is why the holdout exists; quote the holdout number
* Honest limits: top-1 gain is small (Recall@1 0.58 → 0.63; the MRR interval just touches 0); reranking does **not** help the "is this question answerable at all?" decision (AUROC 0.81 before and after), so phase 3 needs a deliberate refusal gate; the holdout is author-written and now also used as a regression floor in tests (do not tune against it); the first holdout run exposed a scoring bug (alternative key phrases), fixed and re-run with identical results, noted in the report
* **Sample-data audit (later change).** After the audit, 84 of the 133 evaluation rows (41 of 64 in `kb_gold.csv`, 43 of 69 in `kb_holdout.csv`) had their expected answer changed because the fact they asked about was removed (the new expected text is the "not stated" sentence in the same section). Re-measured on that text: production retrieval (aliases + rerank) holdout Recall@3 **0.85 → 0.83**, MRR 0.74 → 0.71; dev Recall@3 0.98 → 0.87 (dev was inspected during tuning). FAQ retrieval at the unchanged 0.43 threshold: Hit@1 0.84 both, test utility 0.470 → 0.479. The holdout rows were edited, so treat them as a regression floor, not an independent test any more. Details and the one open decision (FAQ threshold drift alarm) are in `reports/sample_data_audit.md`; the numbers just below and in `reports/kb_retrieval_*.md` are historical
* **Measured on the earlier document text.** The allergens document, FAQ #13 to #16 and two other sources were reworded afterwards to remove unverified claims (see *Allergy safety* below). Re-measured: knowledge-base ranks are unchanged on every row whose expected answer did not change, FAQ retrieval lost one correct answer that was recovered by rewording FAQ #15 (no aliases or thresholds were changed; answer/refuse outcomes are identical to before), and 6 evaluation rows had their expected answer updated (`reports/knowledge_claims_revision.md`). The numbers in this section and in `reports/kb_retrieval_*.md` are historical
* The menu already did "filter by hard rules, then rank by meaning" (filter parsing 0.98 exact-match on 45 queries), so it was left unchanged; exclusion questions ("no nuts", "without dairy") are answered from the allergens document instead

### Phase 3: grounded generation (`rag_answer.py`, `llm_providers.py`)

* **Off by default.** Set `DAILY_DISH_RAG=1` and `GEMINI_API_KEY` (free key from Google AI Studio; `RAG_MODEL` picks the model, default `gemini-2.5-flash`, check the current model names). Try it without the app: `python scripts/rag_demo.py`
* Pipeline: **retrieve** (reranked top 3) → **gate** (skip the model for clearly off-topic input) → **prompt** (numbered passages, "answer only from these, otherwise say you cannot") → **validate** → **answer with sources**, or **fall back** to the best passage as written
* **Gate** (`reports/rag_gate.md`): cosine 0.36, keeping 98% of dev answerable questions and blocking 75% of off-topic messages. It cannot separate "restaurant question we don't cover" from "answerable" (their cosines overlap), so the model has to decide that, and **how well it does is not measured yet (phase 5)**
* **Output checks** (plain code, no second model): valid JSON; citations must refer to passages that were really shown; every number (price, time, count) in the answer must appear in a cited passage, which catches invented prices and opening times; length cap. Any failure, a provider error, a safety block, a rate limit or a timeout shows the passage as written instead. The bot never shows an unchecked generated answer and never crashes on the model
* **Injection**: the guest's message and the documents are marked as data in the prompt, and quotes and angle brackets are escaped so text cannot close a tag or leave an attribute (a test found and fixed an unescaped quote in a source label). The prompt rules are not a guarantee against a determined attacker; the number and citation checks are the backstop
* **Privacy and the free tier**: only the question (phone numbers and e-mail addresses removed) and restaurant text are sent, never names or booking details. Google may use free-tier inputs to improve its products and the limits are low, so answers are cached on disk (`.cache/rag/`) and at most 8 calls per minute are made; beyond that the bot falls back instead of waiting
* Strict by design: an answer that repeats a number from the *question* but is not in the passages also falls back (it is cheaper to show the passage than to guess whether the echo is safe). Phase 5 will count how often that happens
* Tests: 50 new tests with a scripted model and a fake local Gemini server (request shape, key in a header not the URL, plain-mode retry, 400/401/429/5xx, safety blocks, truncation, timeouts), plus app-level tests; **no live call has been measured in the test suite**
* With RAG off (the default) the app still uses the FAQ retriever exactly as before

## 🥜 Allergy safety

**The problem this fixes.** "I am allergic to cashews. Which dishes should I avoid?" used to go to the menu *recommender* and was answered "You might enjoy: Chicken Chettinad, Dal Tadka…". The intent classifier has no allergy class (it was never trained on one) and the menu parser has no idea of negation, so a question about what to *avoid* looked like a request for dishes. Measured before the fix: of 119 allergy-type messages, **0 reached anything allergy-aware** (43 went to the menu recommender, 41 to the FAQ, 15 to "please clarify", 13 to the out-of-scope reply, 7 to the complaint apology).

**How it works** (`allergy.py`, all deterministic, no language model):
* A **rule-based detector** runs *before* the booking flows and the intent classifier. It combines allergy cues ("allergic", "intolerant", "celiac", "anaphylaxis", "doctor said"…), avoidance syntax ("without", "no", "free", "bina", "nahi chahiye"…) and "does it contain…" syntax with an allergen lexicon in English, Hinglish, Devanagari, and common misspellings (fuzzy matching only for long words, so "what" can never become "wheat"). Dish names are masked first, so "Kerala Prawn Curry" is a dish, not a shellfish request. Rules, not a model, because the costs are lopsided: missing an allergy question can hurt someone, while a false trigger costs one extra safe answer
* The **reply is a fixed template** filled from `data/allergen_matrix.csv`. It may say which dishes "our illustrative sample records, which have not yet been verified by the restaurant" list as *containing* an allergen, and it **always** says it cannot confirm any dish is free of it, that cross-contact can happen in any kitchen, and to **speak directly with restaurant staff**. It never says "safe", "free of", "suitable" or "you might enjoy", never describes how this restaurant's kitchen works (separate pans, utensils, changing a dish), and **contains no phone number** (the only number in the project is a placeholder). `reply_is_acceptable` checks every reply for all of that before it is shown. Emergency words add "call emergency services (112 in India)"
* **Defence in depth:** an ordinary menu / FAQ / generated answer to a message that mentions an allergen word (or asks for gluten-free food) gets a safety note appended
* **Gluten:** an ordinary "gluten free options" question still gets the menu, with a cross-contact note ("a gluten-free label on the menu is not a guarantee that a dish is safe for celiac disease or a gluten allergy"). Celiac disease, gluten allergy or medically framed questions go to the safety handler. The menu's `gluten_free` column is never treated as proof of medical safety

**The allergen matrix is SAMPLE DATA and must be verified by the restaurant before any real-world use.** `data/allergen_matrix.csv` holds 40 facts, each with the sentence it came from (`knowledge/*.md` or a `menu.csv` description; a test checks every sentence exists in its source). There is no "free" status at all: the loader rejects it, and every dish/allergen pair that is not listed is `unknown`, which the bot treats as "ask staff". **Nothing in the code can mark it as verified.** There is no flag: the "illustrative sample records, not yet verified" wording is fixed, and a test fails if any setting changes it. Going live is a deliberate, reviewed change: the restaurant checks every row (and adds the missing ones), the `verified` column and the wording are then updated together, and the placeholder phone number and sample documents are replaced.

**Unsupported claims were removed from the sample sources too** (`reports/knowledge_claims_revision.md` has every before/after). The allergens document used to say "ask the server for nut-free options such as Dal Tadka, Chana Masala or Aloo Gobi", "naturally gluten-free", "prepared in a separate pan / with separate utensils", "dishes can be prepared without butter, ghee or cream" and "clean pans for Jain dishes on request"; the FAQ (#13 to #16), `ordering_and_delivery.md` and `menu_guide.md` had similar claims. They now separate **recipe information** (what a menu description lists) from **kitchen handling** (not described, so "please ask staff"), and the Jain Thali ("without onion, garlic or root vegetables") is never conflated with the Jain Paneer Lababdar ("without onion or garlic"). A test scans every sample source for the retired claims. Retrieval impact: knowledge-base ranks unchanged on every row whose expected answer did not change; FAQ retrieval briefly lost one correct answer ("can the chef avoid onion and garlic completely"), recovered by rewording FAQ #15 to state the guest need first, with no aliases or thresholds changed; 6 evaluation rows had their expected answer updated and are documented in that report.

**Privacy.** Nothing about a guest's allergy is saved. The allergy route runs before the booking flow, so "no nuts please" typed at the "any special request?" step is answered and **not** written into the booking notes (the guest is told it was not saved and to tell restaurant staff directly). The feedback log receives a placeholder instead of the question text. `allergy.py` cannot write anywhere (a test checks its imports). Storing an allergy with consent and a retention period is a later design task.

**Evaluation** (`python scripts/eval_allergy.py`, report in `reports/allergy_dev.md`):
* Development set `data/allergy_dev.csv`: 244 messages (150 that must trigger in English / Hinglish / Devanagari / typos / dish-specific / emergency / symptom wording, 15 gluten preferences, 79 that must be left alone, many containing dish or ingredient words). Result after R1-R6: recall **150/150** (95% CI 97.5%-100%), allergen identified correctly 139/139, gluten preference handled 15/15, **0/79 false positives** (95% CI 0-4.6%), 0 replies failing the safety check. Reports print SHA-256 hashes of `allergy.py`, the data and the matrix, so it is clear which detector version was evaluated. **This set was written by the same person who wrote the detector and was used to tune it, so it is an optimistic development number, not a guarantee. 100% on it says nothing about unseen wording**
* **Independent holdout (40 messages written by the project owner), measured once on the Phase 1 detector: recall 19/25 = 76.0% (95% CI 56.6%-88.5%), allergen identified 24/25, gluten preference 4/5, 0/10 false positives, 0 unsafe replies** (`reports/allergy_holdout.md`). This is the honest number for unseen wording. The misses were analysed (`reports/allergy_error_analysis.md`) and rules R1-R7 were added; because those rules were designed after reading the misses, **the holdout is now a diagnostic set only and no longer an independent test**. It was not rerun after the changes and must not be tuned against. A fresh independent batch is needed to measure the effect of R1-R7
* What R1-R7 cover: R1 symptom words (itch, swelling, nausea, tight throat...) count as a reaction cue when an allergen is named; R2 determiners ("avoid *all* nuts", "any dairy"); R3 doubled-letter typos ("wheatt"); R4 Hinglish "contains" questions ("kaju istemal hota hai kya"); R5 Hinglish "avoid karna" verbs; R6 Devanagari allergen words, reaction words and contains/free handling (gluten-free stays a preference); R7 (`app.py`) adds the safety note to the generic clarify / complaint / out-of-scope replies when an allergen word was mentioned (not to smalltalk or booking replies)
* App-level tests run 30 of the dev messages and the booking / feedback / storage conditions through the real Streamlit app; a mutation check (reverting `app.py`) made 44 of the first 47 fail

**Known limits.** Tests cannot prove "never": a novel allergen word, another language, or a very indirect phrasing can still slip past the detector and be answered by the ordinary path (which then at least carries the safety note if it contains a known allergen word). A bare follow-up like "peanuts?" has no cue and is not caught as an allergy until conversation memory exists (it now gets the generic reply plus the safety note). A few harmless messages trigger by design ("do you use fresh milk for chai", "is the fish fresh and safe"). The reply names ingredient *categories* ("nuts") whereas a guest may have one specific allergy (cashew); the list errs on the side of more dishes. English and Hinglish replies only.

## 🛠️ Technologies Used

| Technology            | Purpose              |
| --------------------- | -------------------- |
| Python                | Core Backend         |
| Streamlit             | Web Interface        |
| Sentence Transformers | Semantic Embeddings  |
| FAISS                 | Vector Database      |
| PyPDF2                | PDF Processing       |
| NumPy                 | Numerical Operations |
| NLP                   | Query Understanding  |
| GitHub Actions        | CI/CD Pipeline       |

---

## 📂 Project Structure

```text
Daily-Dish-Chatbot/
│
├── app.py
├── menu_search.py / menu.csv
├── reservation.py / booking_management.py / storage.py
├── notifications.py       SMS / WhatsApp outbox, providers, sender
├── allergy.py             allergy safety: detector, allergen matrix, deterministic replies
├── knowledge_base.py / kb_eval.py / knowledge/   RAG knowledge base: documents, chunking, gold-set evaluation
├── intent_classifier.py / canned_replies.py
├── faq_retrieval.py / eval_harness.py
├── routing.py
├── answer_verifier.py
├── data/faq_aliases.csv
├── data/ models/ reports/
├── faq_loader.py
├── scripts/build_faq_pdf.py
├── tests/
├── requirements.txt
├── README.md
├── .gitignore
├── The-Daily-Dish-FAQ.pdf
│
├── assets/
│   ├── chatbot-ui.png
│   └── architecture.png
│
└── .github/
    └── workflows/
        └── ci.yml
```

---

## ⚙️ Installation & Setup

### Clone Repository

```bash
git clone https://github.com/Anuj2606/Daily-Dish-Chatbot.git
cd Daily-Dish-Chatbot
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

## 🧪 Example Questions

* What are your opening hours?
* Do you offer home delivery?
* Can I reserve a table for 10 people?
* Do you have vegan options?
* Do you host private events?

---

## 📸 Screenshots

FAQ answers with their source and match confidence, a "did you mean…?" prompt when two FAQs are close, and a natural-language menu filter:

![FAQ and menu](assets/chat_faq_menu.png)

A full booking in one message plus a special-requests step, confirmed with a booking ID:

![Booking](assets/chat_booking.png)

---

## 🔮 Future Improvements

* **Grounded answer generation** (the "G" in RAG): an LLM answers from the retrieved FAQ/menu passages and cites them; evaluate faithfulness and refusal behaviour before shipping
* Run the LLM verifier evaluation (needs an API key) and ship it only if the pre-registered criteria pass
* One-time-code (OTP) phone verification before a number receives messages
* Real restaurant data (address, phone, prices, policies) and a real SMS sender registration (DLT, WhatsApp templates)
* Voice interface; more languages

## ⚠️ Known limitations

* The menu, prices, opening hours and booking rules are **sample data** that the restaurant has not verified (banner and footer say so). Address, phone and most policies are deliberately not stated until verified; this makes many answers "not stated" (`reports/sample_data_audit.md`)
* Real SMS / WhatsApp delivery has not been tested against a live Twilio account
* The evaluation sets are small (62–155 queries) and hand-written by the author; confidence intervals are wide and are reported
* Unanswerable questions that closely resemble one FAQ can still be answered confidently
