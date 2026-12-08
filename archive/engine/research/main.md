# Joint long-context compression — research overview

## Problem

The project seeks a benchmark-free way to allocate weight precision, key-value cache precision and grouping, and cache-channel pruning. Its frozen picks must beat grid search and knapsack under the same memory caps. The immediate question is whether the search procedure seldom reaches good allocations, whether calibration data draws change its choices, or whether stable calibration rankings disagree with downstream scores.

## What is established

E-0021 (the audited grid memory recount) supports C-0073 (the original grid picks exceeded their nominal memory caps). The replacement grid at 5.155 gibibytes fits under the repository's accounting and exceeds the cap under two tested alternative conventions. The 5.762 gibibyte replacement fits under all four tested conventions. The verdict therefore needs a frozen memory-accounting convention.

EvoPress reports a trade-off between trying more candidates and reducing scoring variance through staged evaluation. NAS-Bench-101 demonstrates search comparisons in a defined architecture space whose members were evaluated repeatedly. MixQuant uses one offline calibration and a separate greedy solve for each weight budget. Those verified results supply precedents for a fixed-cost comparison of joint allocations. [EvoPress](https://arxiv.org/html/2410.14649v2) · [NAS-Bench-101](https://proceedings.mlr.press/v97/ying19a.html) · [MixQuant](https://arxiv.org/html/2607.23047v2)

## Current hypotheses

C-0094 (what limits joint compression search at fixed cost) is an open problem. The competing explanations are limited proposal coverage, unstable calibration ranks, and a stable score that orders allocations differently from downstream tests. A direct file inspection found one stored aggregate score for each of 10,520 distinct allocations in one historical search. We don't know yet how many have independent repeat scores elsewhere. The cheapest check is to match configuration identities against the existing repeat logs before planning new evaluations.

## Tried and dropped

The graveyard closes G-0056 (divergence along the compressed model's own generated text) and G-0057 (first divergence from reference text) as search metrics after their pool comparisons failed. Archived suffix errors motivate a limited failure-type recount. They leave shared-prefix recovery untested.

## Open questions and next step

C-0074 (complete-answer lookup scoring) remains open. A direct recount from the first-token files found that the knapsack's exclusive first-token successes were mostly paired with a preamble from the archived search configuration at both target budgets. The saved runs stop after that first token. C-0093 (shuffle experiment audit provenance) tracks the conflicting narrative and machine records. The main thread should adjudicate the existing results while the search thread inventories repeated calibration scores and the coverage of independently proposed allocations.

---
_Rewritten at iteration 69 (S2: codex, checked by claude — not approved by the review (claude); read with care). Claim statuses are the ledger's (`knowledge/claims.jsonl`, listed in `knowledge/INDEX.md`); it wins if this text disagrees._
