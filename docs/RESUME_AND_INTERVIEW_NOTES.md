# Resume and interview notes (Daily Dish chatbot)

Every number below comes from a file in `reports/`. If you change the system, re-run the scripts and update the numbers; never quote one you cannot reproduce.

## How to describe it (honest wording)

**One-liner:** Retrieval-based customer-support chatbot for an Indian restaurant (English + Hinglish): semantic FAQ search, intent routing, table booking with cancel/modify, and SMS/WhatsApp notifications, with a measured evaluation harness.

**On RAG, say this:** "I built and evaluated the retrieval stage of a RAG pipeline: embeddings, vector search, similarity-threshold calibration and ambiguity handling. Answers are curated FAQ text rather than LLM-generated. I also built an optional LLM re-ranker, which I have not yet measured." Do **not** say "built a RAG chatbot" without that qualifier; an interviewer who asks "what does the generator see in its prompt?" will find the gap.

## Resume bullets (pick 4–5)

* Built an English/Hinglish restaurant support chatbot (Streamlit, Python) with semantic FAQ retrieval (MiniLM embeddings + vector search), an intent classifier, natural-language menu search and a multi-turn booking assistant; deployed with CI (GitHub Actions) and 577 automated tests.
* Designed an evaluation harness (hand-labelled dev/test/fresh-holdout sets, bootstrap 95% CIs, paired comparisons, pre-registered ship criteria). Recalibrating the similarity threshold raised answer-or-refuse utility from 0.05 to 0.47 on the test split; Hit@1 0.84 (CI 0.74–0.92).
* Improved Hinglish retrieval from 0.14 to 0.77 Hit@1 on an unseen holdout by indexing alias phrasings per FAQ; reported the one pre-registered criterion that failed rather than redefining it.
* Trained a TF-IDF + logistic-regression intent router (macro-F1 0.87 vs 0.33 for the regex baseline) with a cost-model confidence threshold; cut FAQ questions sent to dead ends from 36% to 16% on a fresh holdout.
* Added a "did you mean…?" policy on the margin between the top two matches, halving confidently wrong answers (36 → 15) on a fresh holdout.
* Engineered a race-safe booking backend (SQLAlchemy; SQLite + Postgres): serialised capacity checks per date, optimistic concurrency, versioned audit history, verified with concurrent-thread tests on both databases.
* Implemented SMS/WhatsApp notifications with the transactional-outbox pattern (atomic with the booking, retries with backoff, leased delivery so two workers never double-send, per-number abuse cap, Twilio adapter tested against a fake server).

## Questions you should be ready for

1. **Why did the original threshold refuse most valid questions?** It was an L2 distance cutoff chosen by eye; recalibrating on a labelled dev set with a utility function fixed it (`reports/eval_report.md`).
2. **Why a margin (top1 − top2) rather than the score?** On the pooled development data margin separated right from wrong answers better (AUROC 0.77 vs 0.61), but not on the fresh holdout (0.69 vs 0.74). They catch different failures: margin catches FAQ-vs-FAQ confusion, score catches unanswerable questions.
3. **What failed?** False-accepts 3/8 → 4/8 after adding aliases; "did you mean" fired on 35.3% of questions vs a 35% cap. Both by one query; n is small.
4. **What are the limits of your evaluation?** Small, author-written sets (62–155 queries), wide intervals, and no real user logs yet.
5. **Why an outbox instead of calling Twilio in the booking handler?** A crash or rollback between the booking and the send would either lose the message or send one for a booking that does not exist; the outbox makes both atomic and retryable.
6. **How do you stop two users booking the last table?** One transaction per date holds a lock (SQLite `BEGIN IMMEDIATE`, Postgres advisory lock) across the capacity check and the insert.
7. **What would you do next to make it real RAG?** Add grounded generation over the retrieved FAQ/menu passages with citations, measure faithfulness and refusal rate on a held-out set, and ship it only if it beats retrieval-only on the pre-registered criteria.
8. **Bug you found?** A booking ID ending in "91" followed by a phone number was swallowed by the phone parser (~1 in 256 IDs); found because a test was intermittently red, fixed by extracting the ID first, with a regression test.

## Honest gaps to avoid overclaiming

* Real SMS/WhatsApp delivery was never tested against a live Twilio account.
* The LLM verifier has no measurements.
* Restaurant data is sample data.
* No phone-ownership verification (one-time code) yet.
