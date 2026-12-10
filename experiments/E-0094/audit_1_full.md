# Independent audit of E-0094

## Recomputed verdict

**Hold C-0161.** The 300 shared MATH-500 items support neither replacing the old objective nor killing the long-trace objective. Differences below are percentage points. The intervals are the finalizer's paired bootstrap intervals (10,000 draws, seed 94094), inspected against the locked rules. I independently checked arm counts against generation records and reconstructed the primary differences from discordant pairs. I did not rerun the bootstrap or independently aggregate every line of the consolidated per-unit file.

| Machine row | Correct, long vs old | Long-only / old-only | Difference | Ordinary 95% | Rule A simultaneous 95% | Decision |
|---|---:|---:|---:|---:|---:|---|
| T1 win, +5 | 231 / 216 | 34 / 19 | +5.00 | [+0.3, +9.7] | [−0.7, +11.0] | Exactly meets the point threshold. Adjusted lower bound crosses zero. |
| T24a win, +5 | 267 / 269 | 7 / 9 | −0.67 | [−3.3, +2.0] | [−4.0, +2.7] | Upper bound falls short of +5. |
| T24a kill, below zero | 267 / 269 | 7 / 9 | −0.67 | [−3.3, +2.0] | [−4.0, +2.7] | Direction is inside the noise. LOSS requires upper bound strictly below +2. |

Other decision rows follow. A uses three comparisons at T1 and four at T24a. A2 adds the prefix recipe to each family. Entries give difference [lower, upper], rounded to 0.1 point.

| Long minus rival | T1 A | T1 A2 | T24a A | T24a A2 |
|---|---|---|---|---|
| Uniform | +77 [71,82.7] | +77 [70.8,83] | −0.7 [−4,2.7] | −0.7 [−4,2.7] |
| Old knapsack | +5 [−0.7,11] | +5 [−1,11] | −0.7 [−4,2.7] | −0.7 [−4,2.7] |
| Grid | +7 [1.7,12.7] | +7 [1.3,13] | +0.7 [−2.7,4] | +0.7 [−2.7,4.3] |
| Prefix | — | +5 [−1,10.7] | — | −0.7 [−4,2.7] |
| Progressive transfer | — | — | −1.3 [−4.7,2] | −1.3 [−4.7,2] |

A2 establishes superiority over the family at neither tier. Under B alone, T1 favors the full-trace recipe by +5.0 [+0.3,+9.7]. T24a is unresolved at −0.7 [−3.3,+2.0]. Equality at +2 does not establish prefix sufficiency. The T1 result concerns two allocation recipes, with target identity and reasoning phase changing alongside trace length.

## Per level and outputs

Primary win and kill rows use the same long-minus-old contrast within each tier. These are net correct items divided by the number in each stratum, reconstructed from the displayed per-arm rates and integer denominators. No subgroup intervals were recomputed or supplied in the final tables.

| MATH level | n | T1 net (points) | T24a net (points) |
|---|---:|---:|---:|
| 1 | 27 | +2 (+7.4) | 0 |
| 2 | 56 | +1 (+1.8) | +1 (+1.8) |
| 3 | 64 | +4 (+6.3) | 0 |
| 4 | 81 | +8 (+9.9) | −3 (−3.7) |
| 5 | 72 | 0 | 0 |

| Subject | n | T1 net (points) | T24a net (points) |
|---|---:|---:|---:|
| Algebra | 72 | +1 (+1.4) | −2 (−2.8) |
| Counting & Probability | 23 | −1 (−4.3) | −3 (−13.0) |
| Geometry | 26 | +4 (+15.4) | +1 (+3.8) |
| Intermediate Algebra | 57 | +2 (+3.5) | +2 (+3.5) |
| Number Theory | 37 | 0 | 0 |
| Prealgebra | 50 | +4 (+8.0) | +1 (+2.0) |
| Precalculus | 35 | +5 (+14.3) | −1 (−2.9) |

Only Qwen3-8B and one evaluation task were run. T1 level 4 accounts for eight of the 15 net gains. Level 5 has fewer caps but zero net accuracy gain. The machine field ftype is an outcome of each generation and can differ between arms on the same item. Within an arm, accuracy is 100% for correct and zero for wrong_answer, no_boxed, cap_after_think and cap_open_think. The paired transitions preserve the decision-relevant information.

* **T1, rule C.** Old to long gives 23 cap→correct, 10 correct→cap, 11 noncap wrong→correct and 9 correct→noncap wrong. Net cap recovery is 13/15 (87%), meeting the registered half-gain criterion descriptively. Open-think caps fall from 55 to 34, post-think caps rise from 2 to 5, and unboxed noncap stops fall from 7 to 3. “Finished” in the finalizer includes those unboxed stops. Mean tokens among correct answers fall from 5,102 to 4,938. The T1 uniform W2 arm spends all 4,915,200 generated tokens hitting the cap and answers zero items.
* **T24a, rule C.** The same four transitions are 6, 7, 1 and 2. Both arms have 17 caps. Long moves four from open-think to post-think caps in the marginal counts. Mean tokens among correct answers are 4,706 vs 4,787. There is no positive gain to attribute.
* **Outputs and signals.** On T1 item 142, long hits 16,384 tokens with median margin 12.62 and mean log probability −0.024, while old answers 28800 correctly after 13,082 tokens with margin 3.12. On item 232, long answers 1997/2 and old answers 998. At T24a, long answers 115 for gold 110 on item 214 and caps after closing its thinking on item 224 despite median margin 15.88. In a separate raw-row check, T1 old item 13 stops after 1,340 tokens with closed thinking and no extracted answer. A large margin or an early stop does not establish a correct answer.

## Validity

* **PASS — evaluation coverage.** Twelve production arm records each give 300 items at cap 16,384. Raw correct counts for fp16, T1 uniform/grid/long/short and T24a uniform/old/grid/long/short/progressive agree with the tables at 271, 0/210/231/216 and 269/269/265/267/269/271. T1 old is 197 both-correct plus 19 old-only. The finalizer reports common IDs. Independent duplicate and membership checks across the complete consolidated file were not performed.
* **PASS — production answer scorer path.** Both runners call mathscore.score_ids on generated IDs and write the resulting correctness and failure type. Smoke exercises correct, wrong, open-cap and post-think-cap outcomes. The imported scorer and model assets were unavailable for a fresh token-level rescore.
* **PASS — calibration separation on the recorded check.** The pre-pick probe reports zero whitespace-normalized problem overlaps between the 48 seed-94094 MATH-train items and MATH-500. The calibration record contains 320,411 tokens and retains five capped traces. A selected K option has 48 rows in each of three independently inspected layer files. The original datasets were unavailable for an independent overlap search.
* **PASS — paired generation and rival coverage.** The primary arms share sampled decoding, per-item seeds, template, cap and evaluation IDs. Old J uses the last 512 positions of 16 government reports of length 8,192. Full/prefix dNLL use the same math traces with per-trace means. Old J is itself a reimplementation. The decode-row shortcut differs from its full path by up to 0.000078 on the path probe, comparable to some marginals. Uniform, grid and the applicable progressive transfer are present. T24c was outside branch (iii).
* **FAIL — registered memory feasibility.** The executed accounting places T1 long at 6.220 GiB under 6.235 and T24a long at 18.622 under 18.641. It substitutes modeled KV storage and overhead for each pick's measured non-weight peak. The pick table's padded-engine estimates for these same configurations are 48.44 and 61.82 GiB. Those estimates and the observed 21.20/31.46 GiB total process peaks have different accounting bases from the locked hybrid. Direct evidence of the discrepancy is the cheapest B=1 probe's 24,352,653,312 non-weight bytes (22.68 GiB) before adding packed weights. It already exceeds 6.235 GiB. Thus the measured-non-weight deployment gate is consequential even allowing 1%. The label “fits” applies only to the substituted formula.
* **FAIL — registered dNLL sanity.** The decode comparison passes 13/24 component/trace cases at 4,096 tokens, maximum error 0.00202 against 0.001. Removing the shared fp term gives 47/48 under the revised test. The ranking guard retains four comparisons, all on trace 23. Across all pairs, 91/120 signs agree and zero of eight complete rankings agree. On trace 44 the W L9 and K L22 ordering is reversed. This leaves the accuracy of the evaluated picks intact and limits identification of the objective.
* **FAIL — registered batch sanity and smoke identity.** Recorded smoke passes token identity on four examples for B1 vs B8 at shortened caps, including a progressive switch. The registered eight-item B1/B24 test on the evaluated engine is unverified. Lane scripts use the smoked run94 and run94pg entry points in production. The smoke hashes do not independently establish byte identity of all imported production dependencies. No smoke manifest was supplied.
* **FAIL — every job exit confirmed.** The main generation lanes x6m0–4 and x7prog stamp EXIT 0. Earlier failed and terminated lanes have nonzero exits. The available x8c4 log has START but no EXIT match, and I could not corroborate its terminal state with a scheduler record or complete a ledger-wide reconciliation.
* **PASS — lock.** The SHA-256 of prereg.md and prereg.lock both give 7f12651e22c2798381d30fc1c321090d24b6c8b67737a21bcc92b2b2babd58e3.
* **PASS — branch used for inference.** With repricing at 464.4 tokens/s, branches (ii) and (iii) cost 41.97 and 33.35 GPU-hours respectively. Without repricing (ii) would fit at 38.87. At 396.9 tokens/s (iii) is first to fit even without repricing. The reported verdict applies to the two evaluated tiers.
* **PASS — available aggregates.** final/tiers.json and final/tables.md agree to displayed precision on the decision rows, and the production counts support the point estimates. No metrics.json or results figure was supplied for the requested additional check.
* **PASS — relied-on method titles.** Verified the titles for PM-KVQ, KIVI, ThinK, AWQ and the KVTuner search precedent. The locked prereg has no Published reference numbers section or reproduction tolerance. E-0089's figures are internal antecedents at a different budget. I did not authenticate the rest of the background bibliography. [PM-KVQ](https://arxiv.org/abs/2505.18610) · [KIVI](https://arxiv.org/abs/2402.02750) · [ThinK](https://arxiv.org/abs/2407.21018) · [AWQ](https://arxiv.org/abs/2306.00978) · [KVTuner](https://proceedings.mlr.press/v267/li25dd.html)

## Against published work

Arm 6 is the project's W4, group-128 progressive transfer on Qwen3-8B, switching KV4 to KV2 after 11,776 generated tokens. It scores 271/300 (90.33%). The switch probe prices it at 18.612 GiB and the next tested switch, 11,904, at 18.729 GiB above the executed cap. PM-KVQ reports up to 8% improvement over its baselines across its own long-CoT settings. That improvement and this arm's absolute accuracy have different estimands. No matched published value, numerical difference, difference interval or tolerance decision exists for this configuration. Reproduction of the paper's method remains open. [PM-KVQ paper](https://arxiv.org/abs/2505.18610)

```audit
pass: false
verdict: hold
interval: "Long minus old, simultaneous 95%, points: T1 +5.0 [-0.7,+11.0]; T24a -0.7 [-4.0,+2.7]. Inspected bootstrap intervals."
full_run_verified: true
scope: "Observed accuracy of the executed proxy-selected allocations on 300 paired MATH-500 items, Qwen3-8B, 16K cap, two modeled budgets. C-0161 held. Feasibility at the locked measured-non-weight budgets is unverified."
published:
  - {ref: "PM-KVQ, long-CoT comparisons", published: "up to 8% improvement", ours: "90.33% absolute accuracy", diff: "undefined, including uncertainty", status: "not comparable", note: "Project schedule transfer, different model and comparison."}
blocking:
  - {class: D, flip: "modeled-budget hold -> unscorable at the registered deployment constraint", bound: "Cheapest B1 probe alone uses 22.68 GiB non-weight vs 6.235 GiB allowed in total.", finding: "Formula-based admission does not verify per-pick feasibility under packed W plus measured non-weight peak.", fix: "Retain the modeled-budget hold only. Apply the registered measurement and replacement rule before recording a deployment verdict."}
nonblocking:
  - {class: V, flip: "hold -> hold for the implemented proxy", bound: "13/24 registered checks pass; 29/120 pair orders reverse.", finding: "The ranking guard does not validate decode-exact component costs.", fix: "Name the simulated scorer in the claim and confine the T1 recipe result to its evaluated picks."}
```
