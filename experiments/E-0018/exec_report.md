# E-0018 execution report — Does the current prefix's competitor set matter? (C-0039)

**Summary.** E-0018 was not run because the inputs it needs do not exist. The prereg asks for archived Qwen3-8B *prose* head-input states: several prefixes per document, for FP16, the knapsack allocation and `s0le` (the allocation picked by the J-search) at 5.155 and 5.762 GiB. It would then score each error on its own competitor span and on spans borrowed from same-document "donor" prefixes. The only archived head-input states are E-0011's. Those come from synthetic classification and retrieval prompts, with one decision position per prompt order and no grouping by document. The prereg allows 0 additional GPU-hours. So no donor map can be built, and both registered metrics have no data. No jobs were submitted and no compute was used.

## Question
For C-0039 (the knapsack allocation has smaller error than `s0le` in the span of the answer-minus-competitor unembedding directions), is the knapsack's projected-error advantage larger when each prose prefix is scored with its own five competitors than when it is scored with competitors borrowed from a matched donor prefix?

## What was checked (one-real-item step, prereg Hard rule 2a)
The first step was to build one recipient and its donor set from archived data. These are the sources that were inspected (details in `results/input_inventory.json`):

| Source | Contents | Usable for E-0018? |
|---|---|---|
| `experiments/E-0011/results/raw/fp16.npz` | Post-norm states `H` [201 prompts, 4 orders, 4096], gold ids, top-5 competitor ids `COMP` [201,4,5], lm_head rows `WROWS` [201,4,6,4096] | No. The prompts are synthetic (`cls` word→letter classification and `kv` code-word retrieval). Each prompt order has a single last-token position, and there are no documents with several prefixes, so no same-document donors exist. |
| `experiments/E-0011/results/raw/{knap,s0le}_{5.155,5.762}.npz` | `H` [201,4,4096] for the same synthetic positions | No, for the same reason. |
| `search/save/spec/Qwen3-8B_H1q.jsonl` (gov_report prose, the source of C-0065) | Scalar summaries per run (J, q1–q4, wdm2, dm2) | No. It has no hidden states and no per-prefix token ids. |
| `experiments/E-0010/results/full/reps_*.npz` | Scalar arrays `c8`, `c6`, `d` [30000] | No. It has no hidden states. |

Coverage result: 0 eligible prose documents, 0 eligible recipients, 0 donors. The prereg makes the contrast unassessable when fewer than 3 common documents have at least one eligible recipient.

The ledger had already flagged this gap. The iteration-34 notes on C-0057 (current competitors receive extra protection) say that E-0018 "cannot run as registered, because it needs prose prefixes grouped by document and E-0011 stored one synthetic decision position per prompt order". The C-0039 notes also say that the prose prediction has not been measured.

## Prerequisite status (prereg decision rows 1–2)
E-0011 passed its audit, but it measured synthetic prompts, not prose. On those prompts the registered C-0039 pattern held at 0 of 2 target budgets. At 5.155 GiB, both projected energy (−5.29, 95 % CI [−7.49, −3.10]) and total energy (−869, 95 % CI [−1396, −321]) were lower for the knapsack. At 5.762 GiB the projected difference was −0.33 [−0.74, +0.09] and the total difference was −31 [−57, −4]. All of these are knapsack minus `s0le`, in squared hidden-state units, over 201 base prompts. No full-sample *prose* reversal has been measured, so the conditional prerequisite of this prereg has not been established on its intended data. It is left to S8 to decide whether row 1 (parent falsifier met) or row 2 (prerequisite unresolved) applies.

## Commands, environment, compute
No commands were run through the job command. The only actions were local, read-only inspections of the files listed above: loading the npz key shapes and reading the first record of the jsonl. GPU-hours used: 0.

## Known-answer fixtures
Not run. The fixtures (FP16 self-difference, isotropic r/d fraction, in-span fraction, donor-map and eligibility tests) validate a pipeline that would only matter once real inputs exist. No analysis code was written, because the prereg cannot be executed on any available data.

## Results
| Metric (knapsack − s0le) | Predicted | Observed |
|---|---|---|
| own_minus_donor_5_155_gib | < 0 | no data (0 eligible recipients) |
| own_minus_donor_5_762_gib | < 0 | no data (0 eligible recipients) |

`results/metrics.json` holds empty lists for both metrics. `results/figures.yaml` is empty.

## What would make it feasible
A redesign with nonzero GPU budget would be needed. It would run FP16, knapsack and `s0le` at 5.155 and 5.762 GiB over prose documents (for example the 16 gov_report documents behind C-0065, last 512 tokens). It would save the post-final-RMSNorm state and the FP16 top-6 token ids at every scored position, plus the document id and position. Based on E-0011's throughput (about 0.25 s per position-batch per arm on L40S), this should take roughly 1 GPU-hour or less, but that is an estimate, not a measurement. The first step of such a run should be the prose full-sample reversal test itself (E-0011's metric on prose), because E-0018 is conditional on it.

## Deviations
- The experiment was not executed: the required inputs are absent and the budget allows 0 GPU-hours (`infeasible: true`).
- The known-answer fixtures were not run.

## Changed files outside the experiment directory
None.
