# S1 Diagnose: main thread, focus on retrieval claims C-0043, C-0054, C-0055 and C-0056

## Summary

The four focus claims are about json_kv, the synthetic key-value retrieval task in HELMET. Three of them are rival explanations of how compression breaks retrieval:
- **C-0043:** two keys collide.
- **C-0054:** a favoured context position captures queries meant for other keys.
- **C-0055:** the model finds the right record but corrupts the multi-token copy of its value.

The fourth, **C-0056**, says retrieval contributes too little at the target budgets to matter.

I read the archived per-task table (`/login2-data/leesangjun/SJ/actquant/search/save/rule/all_budget_task_tokens.json`). At both target budgets json_kv is at ceiling, and its point difference favours s0le (the project's J-search pick), not the knapsack:
- at 5.155 GiB, knapsack 98.5 vs s0le 99.5, difference −1.0 [−3.0, +0.5];
- at 5.762 GiB, knapsack 99.0 vs s0le 99.5, difference −0.5 [−2.5, +1.0];
- each on 200 items, paired 95 % intervals [OBS: save/rule/all_budget_task_tokens.json].

So C-0056 is almost certainly true, and the three mechanism claims can only explain the 4.548 GiB json_kv gap (knapsack +19.0 [+12, +26], 200 items) [OBS: same file], not the target-budget wins [INFER]. I am fairly confident in that conclusion. It needs only a formal zero-GPU audit.

I propose three experiments, ranked by information per GPU-hour:
1. A zero-GPU archive audit that settles C-0056 and classifies the archived 4.548 errors.
2. A ~2 GPU-h teacher-forced per-token profile on the same archived items.
3. A ~8 GPU-h synthetic crossed probe, run only if the first two leave the mechanism ambiguous.

A further point concerns priority. Once C-0056 is confirmed, the retrieval mechanism threads should drop in priority, below the metric/method threads (T10, T11, T07), as the PI's 12-03 directive requires [INFER].

## Context the proposals rely on

| Fact | Source |
|---|---|
| At 4.548 GiB, json_kv: s0le 59.0 %, knapsack 78.0 %. 50 items are correct only for the knapsack and 12 only for s0le. | [OBS: save/rule/all_budget_task_tokens.json] |
| At 5.155 / 5.357 / 5.762 GiB, json_kv is 98.5–100 % for both arms, and no interval excludes zero. | [OBS: same file] |
| Knapsack minus s0le, 8-family macro (the average of eight task-family scores): +0.87 [+0.11, +1.60] at 5.155 and +1.06 [+0.38, +1.75] at 5.762. | [OBS: CHARTER §4] |
| On s0le's 4.548 json_kv failures, the teacher-forced gold first token is top-1 on 88 % of items. Teacher-forced gold-span log-prob separates success from failure with AUROC 0.952, against 0.675 for first-token margin. | [OBS: context/LEDGER.md Dec 2 AUDIT1; context/PROJECT_recent.md 12-02 00:57] |
| Stored gold-span log-prob at 4.548 (s0le −6.06, knapsack −2.23) was reproduced on L40S. | [OBS: context/PROJECT_recent.md 12-02 02:53] |

The first-token fact already favours C-0055 (copy corruption after a correct start) over C-0043 and C-0054. Both of those predict a wrong record from the first value token on [INFER]. But that fact is teacher-forced. Nobody has classified what the generated wrong answers actually are: another record's value, a near-miss of the gold value, or a format failure. The attention-W part-swap results (G-0143) are forbidden knapsack variants and carry no weight here. I do not use them.

## Proposal 1: Zero-GPU archive audit, C-0056 contribution plus error-identity classification at 4.548 GiB (top)

**Targets.** C-0056 (decisive), and C-0043 vs C-0054 vs C-0055 (discriminative, on the only budget with a gap).

**What is measured.**
1. **C-0056 contribution.**
   - For each of 5.155 and 5.762 GiB, compute json_kv's weighted contribution to the knapsack-minus-s0le 8-family macro: the json_kv difference times the Recall family's weight. If Recall is json_kv alone, that weight is 1/8 [INFER, to be confirmed from the scorer].
   - Use a paired item bootstrap, jointly resampled with the other families so the contribution's interval is correct.
   - Practical-importance threshold, fixed here: **0.25 macro points**, about a quarter of either target-budget macro difference.
   - Disclosure: the archived json_kv rows were already seen before this threshold was set (here and in the R18 review: "s0le 199/200 at both"). The audit is therefore confirmatory, not blind. With differences of −1.0 and −0.5 points, no reasonable threshold changes the conclusion: the interval upper bounds imply at most +0.06 and +0.13 macro points.
2. **Error-identity classes.** For every wrong generated json_kv answer at 4.548 GiB for each arm, read from stored generations and rebuilt, hash-checked prompts, assign exactly one class:
   - **R (rival record):** the output equals another record's complete value in the prompt.
   - **N (near-miss):** the output shares a non-empty prefix with the gold value and is closer in normalised edit distance to the gold value than to any other record's value. Also record the first wrong character or token index.
   - **F (format):** empty, placeholder, repeat, or abstention.
   - **O (other).**
   
   Also record the gold record's index among all records (as a quintile) and, for class R, the rival record's index and its distance from the gold record.
3. The same classification on the knapsack's 12 exclusive losses, as a symmetric check.

**Predictions.** "Excess errors" means s0le's exclusive failures at 4.548, the 50 items correct only for the knapsack.

| Reading | C-0043 (key collision) | C-0054 (position capture) | C-0055 (copy corruption) |
|---|---|---|---|
| Dominant class of excess errors | R | R | N |
| First wrong token index in excess errors | 1 (the first value token) | 1 | > 1 |
| Rival record location (class R) | Near the gold record or similar key; no fixed slot | Concentrated in one index range regardless of the gold record | Not applicable |
| Excess error rate against gold-record position quintile | Flat | Varies with position | Flat |

If the excess errors are mostly class F, all three claims miss the 4.548 failure. That would be a new observation pointing to format collapse instead, already seen elsewhere in the knapsack's own low-budget losses [OBS: context/PROJECT_recent.md 12-01 22:05].

**Smallest setup.** Stored HELMET-200 json_kv generations for s0le and the knapsack at 4.548, 5.155 and 5.762 GiB under `save/awq_table/*/m_helmet200_a100`. Stored prompts are rebuilt with the existing hash check (assert at least 95 % match). CPU only, via the documented `--gpus 0` job route.

**Known-answer sanity checks.**
- Recompute the archived per-task differences exactly: +19.0 at 4.548, −1.0 at 5.155, −0.5 at 5.762.
- Run the classifier on a synthetic list where each answer's true class is known: an exact copy of another record's value, a one-character mutation of the gold value, an empty string. It must reproduce those classes 100 %.

**Cost.** 0 GPU-h, about 1 CPU-h.

**What each outcome changes.**
- **Contribution upper bound below 0.25 at both budgets:** C-0056 becomes supported (audited archive observation). C-0043, C-0054 and C-0055 are restated as "4.548 GiB only" mechanisms. Their thread is deprioritised below the metric/method threads. Next stage is S8 for this thread, then S2/S3 effort goes to metric threads.
- **Excess errors mostly N with first wrong index > 1:** C-0043 and C-0054 are falsified as explanations of the archived 4.548 gap, because their shared prediction (rival-record answers) fails. C-0055 gains archive support, which Proposal 2 then sharpens.
- **Mostly R:** C-0055 is falsified for the archive. Proposal 3 then separates C-0043 from C-0054.
- **Mostly F:** all three are weakened, and a format-collapse claim is drafted (next free id C-0064).

## Proposal 2: Teacher-forced per-token copy profile on the archived 4.548 GiB json_kv items

**Targets.** C-0055 against the C-0043/C-0054 pair. This tests C-0055's second prediction: the correct suffix token loses logit support after a correct prefix.

**What is measured.** For FP16, s0le@4.548 and knapsack@4.548 on all 200 items, teacher-force the gold value through the real compressed cache path. At each value token, record:
- the log-prob and rank of the gold token;
- the margin over the strongest alternative;
- whether the strongest alternative equals the token at the same index of any other record's value. That match is the rival-record signature.

Summaries:
- the index of the first teacher-forced break (gold not top-1);
- the share of breaks whose top alternative is a rival record's token;
- the paired s0le-minus-knapsack margin profile by token index.

If the stored logit pass (`save/logit/Qwen3-8B_a.jsonl`) already holds per-token rows, this becomes zero-GPU. Whether it does is unknown. The cheapest check is to read that file's field names.

**Predictions.**

| Reading | C-0043 / C-0054 (wrong record) | C-0055 (copy corruption) |
|---|---|---|
| Where s0le's margin deficit concentrates | First value token | Suffix tokens, after a correct prefix |
| Top alternative at the break | A rival record's token at the same index | A token found in no record's value at that index |
| Paired deficit on suffix tokens given a correct prefix | About zero | Below zero for s0le, interval excluding zero |

**Smallest setup.** Existing archived items and intact configs only (no hybrids). One L40S job per config, run with no_grad and smoke-tested on one item first.

**Known-answer checks.**
- FP16 gold top-1 at every value token on at least 98 % of items.
- Summed per-token log-probs reproduce the stored gold-span means (s0le −6.06, knapsack −2.23, within ±0.1).

**Cost.** About 1.5–2 L40S GPU-h, or 0 if per-token rows exist.

**What each outcome changes.**
- **Suffix deficit present and breaks not rival tokens:** C-0055's logit prediction is supported (audited diagnosis on verdict items, labelled as diagnosis only). C-0043 is falsified on the archive.
- **Breaks mostly rival-record tokens at index 1:** C-0055 is falsified, and Proposal 3 runs.

In either case the result also feeds T10 (C-0039, error energy in the answer-discriminating subspace). It shows whether the decisive errors sit at confident, low-entropy copy tokens. T10 can use that without this thread proposing a metric.

## Proposal 3 (conditional): Synthetic crossed payload × position × key-similarity probe

**Targets.** C-0043 against C-0054. Run it only if Proposals 1–2 show rival-record errors.

**What is measured.** Fresh synthetic 16K json-style key-value prompts, generated with a new seed and never verdict items. Design:
- 64 independently drawn base record pairs (A, B), with the query always for A.
- Crossed factors:
  - payload exchange (swap the values of A and B);
  - whole-record position exchange;
  - key-prefix similarity between A and B: 0, 8, 16 or 24 shared hex characters.
- That gives 1,024 prompts per config.

Per prompt: greedy answer (classified R/N/F/O as in Proposal 1), teacher-forced log-probs of A's and B's values, and the first-break analysis from Proposal 2. Statistics are paired between arms, with a cluster bootstrap over base pairs.

**Predictions.**

| Reading | C-0043 | C-0054 | C-0055 |
|---|---|---|---|
| Wrong answer after a whole-record position exchange | Follows the record | Follows the slot | Near-miss of the queried value |
| Wrong answer after a payload exchange | Rival's value (record-bound) | Value in the favoured slot | Follows the difficult payload |
| Excess error rate against key similarity | Rises | Flat | Flat |
| Excess error rate against record-to-query distance | Flat | Changes | Flat |

**Arms.**
- FP16;
- s0le and knapsack at 4.548 GiB, where the archived gap exists;
- s0le and knapsack at 5.155 GiB as a negative control, where no gap is predicted.

All arms are intact configs. No knapsack-derived configs are built.

**Known-answer check.** Add a control set in which A and B carry the identical key with different values. That makes a true collision by construction. FP16 must split between the two values, and the classifier must label those answers class R.

**Cost.** About 8 L40S GPU-h (5 configs × about 1 h of 16K prefills, plus overhead), under the 64 GPU-h cap.

**Nearest earlier attempt.** G-0065, the closed KVR synthetic key-value retrieval selector. It scored recall accuracy as a selector across configs. This probe records error identity on two fixed arms, which G-0065 never measured, and proposes no selector. No revival is claimed.

**What each outcome changes.** Whichever claim's row matches becomes supported for 4.548 GiB only, and the others are falsified. The scope limit holds if Proposal 1 confirms C-0056.

## Proposals dropped

- **Position-only re-analysis of archived errors as a separate experiment.** Folded into Proposal 1, which already records gold-record position.
- **K/V cache-precision sweeps.** The only evidence on K/V comes from forbidden knapsack part swaps (G-0143, which carries no weight). And at the target budgets no retrieval loss exists for cache precision to predict (this also bears on T06 / C-0034).

## Effect on other threads

- **T06 (C-0034, key precision predicts retrieval loss):** there is no target-budget retrieval loss to predict. Its relevance is limited to 4.548 GiB [INFER].
- **T11 (C-0051, gold-document position):** unaffected. That claim concerns synthetic shuffle agreement, not archived json_kv.
- **C-0054 citation:** the claim cites arXiv:2307.03172 ("Lost in the Middle"). I did not re-verify that citation in this session, so I put nothing in a refs block.

## Why the top proposal beats the others

Proposal 1 costs zero GPU-hours, and it answers the question that decides whether the retrieval mechanisms matter for the charter at all. The archived rows already show json_kv at ceiling, with the point difference against the knapsack at both 5.155 and 5.762 GiB. A formal audit therefore very likely confirms C-0056 and moves effort to the metric/method threads the PI prioritised.

In the same pass, classifying the generated 4.548 errors (rival record vs near-miss vs format) can falsify C-0043 and C-0054 together, or C-0055 alone, using data that already exists. Proposal 2 adds the logit evidence for 2 GPU-h at most. Proposal 3 is the most complete discriminator, but it costs about 8 GPU-h and can only matter for 4.548 GiB. So it should wait for the archive to show it is needed.