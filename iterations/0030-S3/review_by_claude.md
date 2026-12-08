Both candidates are read and their evidence is checked against the charter, the ledger and the graveyard. Here is the review.

# Phase B review: C-0037 (memory miscounting) and C-0043 (compressed keys collide in retrieval)

## Summary
Both candidates propose competing explanations for why the knapsack baseline beats `s0le` (the project's J-search pick) on Qwen3-8B at 16K, at 5.155 and 5.762 GiB. Neither has a fatal flaw. I checked their factual claims against `CHARTER.md`, `context/LEDGER.md` and `knowledge/graveyard.jsonl`, and the claims hold, with one misleading reading in B noted below. B is more useful for the next step. It includes the main "boring" alternative: retrieval may not matter at the target budgets, because the ledger shows no json_kv effect surviving Holm correction at either target. It also names a 0-GPU-h discriminating measurement that works on stored outputs. A's main contribution is a sharper synthetic protocol that crosses payload and position. That protocol should survive as the follow-up probe.

## Candidate A

**Fatal flaws.** None. A says that retrieval may contribute little at the targets ("If retrieval contributes little at a target… leaving most of that target's aggregate advantage unexplained"). But it does not make this a hypothesis, and it does not use the ledger's fact that only `trec_fine` (+7.9) at 5.155 and `trec_coarse` (+9.7), `samsum` (+1.9) and `multi_news` (+0.8) at 5.762 survived taskwise Holm correction (LEDGER, Dec 1). This is a serious omission but not invalidating, because A flags the gap in prose.

**Evidence problems.**
- The citation arXiv:2307.03172 (*Lost in the Middle: How Language Models Use Long Contexts*) is a real paper with the correct title. Its use here, as general evidence that retrieval depends on position, is appropriate.
- A tags "json_kv suffix-copy error" as `[OBS:CHARTER.md]`, which is correct (CHARTER line 82). However, A does not use the stronger ledger observation that 69 of 178 json_kv items at 4.548 had the correct first token ranked top-1 and still failed. That observation bears directly on its "payload continuation failure" hypothesis.

**Fixable weaknesses.**
- The only "boring" hypothesis is memory miscounting. A has no variance or task-contribution hypothesis, although the stage asks for one.
- A names as most discriminating a GPU probe whose cost is "unknown until one complete prompt is timed". It does this even though stored json_kv generations exist and could separate wrong-record from near-miss answers at 0 GPU-h. The ranking by discrimination per GPU-hour is therefore weak.
- The hypotheses have no numbered unique-prediction / falsifier / evidence structure. These are packed into table cells, which makes the predictions harder to audit.

**Unique value (should survive into the synthesis).**
- The fully crossed design (payload exchange × position exchange, both keys queried, payloads sharing a prefix but with distinct identifying tokens).
- The four-way answer scoring: exact target, exact rival, identifiable but corrupted, or other.
- The point that a shared prefix makes a wrong-record answer look like a late copy error. A therefore locates the first record-identifying token and measures the conditional suffix logit on a common correct prefix. This is the cleanest way to separate collision (H2) from copy failure (H4).
- The inference rule: compute uncertainty over independently drawn base record pairs, and treat queries and rearrangements within a pair as repeated measures.

**Clarity.** This is mostly readable. "Intermediate outcomes remain unresolved" for C-0037 needs an example. The opening never gives the 4.548 macro result's role as a trade, which the reader needs.

## Candidate B

**Fatal flaws.** None.

**Evidence problems.**
- All the numbers I checked match the bundle:
  - json_kv +19.0 at 4.548
  - the Holm survivors at both targets
  - 69 of 178 failures despite a top-1 first token
  - 60 of 178 bare "unanswerable" outputs
  - the G-0143 swap values (−6.06, −2.23, −5.92, −8.74)
  - the 0.020 GiB overspend
  - the 0.5 % old-box overspend
  - every 128K pick overspending
- The H4 evidence says "V-only at −5.92 and MLP at −8.74 gold-span log-prob vs `s0le` −6.06". This is misleading as support for value-readout corruption. A V-only swap of −5.92 is *slightly better* than `s0le` and far from the knapsack's −2.23, so the data does not single out V. The same swap also gives the attention hybrid (−1.74) most of the knapsack's gain. That pattern fits attention-side addressing (H2/H5) at least as well. B also correctly notes that G-0143 is a forbidden why-ablation, so it should carry little weight either way.
- The H5 mechanism ("ThinK pruning removes low-frequency RoPE channels that long-range attention relies on") is untagged. It should be `[SPEC]`.
- The R² = 0.99998 attributed to G-0118 was not in my grep matches. I could not confirm it, so it should be verified.
- B honestly states that it ran no literature search and gives no citations. That is acceptable, but it misses the position-sensitivity literature that A cites.

**Fixable weaknesses.**
- H3 (obsolete or superseded value) depends on duplicate keys that the json_kv generator may not contain. B admits this. It should be parked until a grep of the stored prompts confirms duplicates exist.
- M2 (archived error-type classification) can only discriminate where the arms differ in errors at the targets. If H6 holds, M2 is uninformative there and only informs 4.548. B should state this ordering explicitly: run M3 first.
- The H2 prediction that errors "rise as key edit distance falls" assumes the json_kv keys vary in similarity. That is unchecked.

**Unique value (should survive into the synthesis).**
- H6: retrieval is irrelevant at the targets, backed by the ledger's Holm survivors.
- The 0-GPU-h measurements: M1 (byte recount), M2 (classification of the stored json_kv errors) and M3 (json_kv contribution with its confidence interval at the targets).
- The point that 69 of 178 failures with a correct first token favour copy corruption over collision at 4.548.
- The note that T10 should reuse the teacher-forced passes.

**Clarity.** This is good overall. Thread IDs (T09, T10) are named but get only a short description. "C-0044" appears without a description.

## Head-to-head
B is more useful next. It grounds the analysis in the ledger, adds the boring hypothesis that json_kv does not matter at the targets (the one most likely to be true), and picks 0-GPU-h measurements on stored outputs before spending GPU time. Neither the byte recount nor the error classification needs a GPU. A's crossed payload × position probe with conditional suffix logits is the better design for the synthetic follow-up. The synthesis should adopt it as M4 if M2 and M3 show a resolved retrieval share at either target. B's reading of the V-swap numbers as support for copy corruption should be dropped.

```verdict
preferred: B
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```