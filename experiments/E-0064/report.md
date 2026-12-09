status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0064: Weyl-8 vs EF-8 recovery on GDN integer states (C-0151). Fix round exec_5: ready for the pre-launch check

Code hash: **8da834d2da42268f7437364e17e58f90699c67f8c08efd4849ff091869c2feb4** (exec_5; exec_4's 026b2872… is superseded; exec_3's e572ac0e… and exec_2's 62a241b0… and exec_1's c73ac9c9… are superseded).
- The code is built against the **locked prereg rev 4** (sha256 a1362d2a…). prereg.lock matches, and score.py reports lock_ok true.
- Nothing has run on the 300 verdict ids.
- This round fixes all 5 issues in launch_1.md. The tests, the smoke (2 train items) and the prereg (v) dev re-check were then rerun on the new hash.
- Full details are in results/smoke/smoke.md (the exec_2 section on top).

## Milestones
- [x] code (exec_1). exec_2 changed scorer.py, run_eval.py, aggregate.py, finalize.sh, smoke.sh, devcheck.sh, test_scorer.py and test_aggregate.py, and added sampler.py and test_sampler.py.
- [x] **Fix 1, stop and cap.** generate() now stops on the tokenizer EOS 248046 only, with eos_token_id=248046 and pad 248044.
  - The scorer no longer treats pad 248044 as a stop. A body token 248044 is counted in `n_pad_in_body`.
  - An answer gets credit only if EOS lands before slot 4,096 (index ≤ 4094). An EOS in the cap slot is typed cap_* and flagged `eos_in_last_slot`.
  - Tests:
    - pad_only_no_stop → cap_after_think (it was "correct" in exec_1).
    - stop_at_last_slot → cap_after_think (it was "correct").
    - New: pad_then_eos → correct, and stop_one_before_last_slot → correct.
- [x] **Fix 2, integer gates.** Every point gate is decided on integer counts:
  - Gap ≥ 0.10 ⇔ 10·(c_ef8−c_rtn8) ≥ n.
  - R ≥ 0.8 ⇔ 5·Δw ≥ 4·Δe.
  - R ≤ 0.3 ⇔ 10·Δw ≤ 3·Δe.
  - Cap rule ⇔ 20·(k_w−k_e) ≤ n.
  - The bootstrap uses per-resample integer counts and paired count differences.
  - Tests:
    - The launch check's case (EF 90, RTN 60 shared, Weyl = EF, n 300) now gives **WIN with R = 1**. In floats, 0.3−0.2 = 0.09999999999999998 fails the gate.
    - Exact boundaries: R = 0.8 with cap gap 15/300 → WIN; 16/300 → HOLD; R 0.79 → HOLD; R = 0.3 → KILL; R 0.31 → HOLD; gap 29/300 → INCONCLUSIVE.
- [x] **Fix 3, R interval.** Every resample with a nonzero denominator keeps its ratio, negative denominators included.
  - Zero-denominator resamples (R undefined) follow a stated **convention: they enter the 2.5th percentile as −inf and the 97.5th as +inf**.
  - So they can only widen the interval and count against both WIN and KILL. If more than 2.5% of resamples have a zero denominator, the interval is (−inf, +inf).
  - Counts of zero- and negative-denominator resamples are reported in metrics.json.
  - Test: 700 resamples with ratio −2 among 10,000 → lower −2.0 (the old denb > 0 filter gave 0.5). 2% zeros → [0.8, 0.8]; 3% zeros → (−inf, inf).
- [x] **Fix 4, sampler** (code/sampler.py). It calls HF's own warpers in generate()'s order for E-0063's call: TopK(20), which keeps ties at the 20th logit, then TopP(0.95), then MinP(0); temperature 1.0 is skipped as HF skips it. It then takes the float32 softmax.
  - Per-item seeds are kept: item i uses a CPU generator seeded 64000 + i.
  - Each step draws one float64 uniform and maps it through the inverse CDF in token-id order. This samples the reference distribution exactly, but it is not HF's multinomial random stream.
  - **Equality shown** (results/smoke/sampler_test.json). The reference is the list built by `GenerationMixin._get_logits_processor`. On 3 fixed logit vectors with ties at the 20th logit (ties surviving top-p, ties cut by top-p, random vocab with a forced tie), the kept sets are equal and the **max abs prob difference is 0.0**.
  - The exec_1 sampler differed by up to 0.018 on the same vectors.
  - 400k draws vs p: max z 1.65. Chi² vs torch.multinomial: 13.3 (df 19, critical value 43). No zero-probability token was drawn.
  - An item's draws are the same alone and inside any batch.
  - Real data hit this case: **2B weyl8 kept 21 candidates at 2 steps** of the smoke, where exec_1 would have cut to 20.
- [x] **Fix 5, full-run validation.** `aggregate.py --full`, which finalize.sh now uses, validates before writing anything.
  - It requires every model {4B, 2B} × arm {rtn8, weyl8, ef8, ef62, pace48, fp} to have exactly one split-"test" row per verdict draw id: 300 rows, no duplicates, missing or extra ids, and no non-test rows.
  - Otherwise it exits 2 and writes nothing: no per_unit.jsonl, no flags, no finalize.done.
  - Without --full, test-split rows are refused. finalize.done is written only under --full.
  - Tests:
    - A complete set gives rc 0.
    - These each give rc 2 with nothing written: one id missing, a missing file, one train row (mixed split), a duplicate id, and test rows without --full.
- [x] tests.log: test_scorer (11 cases), test_aggregate (15 outcomes, 3 R-interval checks, 6 validation cases) and test_sampler all report ALL_PASS.
- [x] **smoke3** through the production runner: 2 train items × 6 arms × 2 models, 12 jobs (E-0064-smoke3-*), all rc 0.
  - `score.py --results results/smoke`: hold, **problems []**, lock_ok true. The win and kill rows show values (0.0, n 2).
- [x] **known-answer contrast** on the current code:
  - R expected +0.9333, computed 0.9333 [0.876, 0.978] → WIN → score.py promote.
  - R expected 0.0556, computed 0.0556 [0.012, 0.109] → KILL → score.py kill.
- [x] **prereg (v) dev re-check, corrected scorer and sampler, passes** (E-0064-devcheck2-4B-{rtn8,ef8}). On the 40 train dev items (4B), rtn8 got **6/40** and ef8 got **20/40**.
  - ef8 − rtn8 = **+0.35 [0.175, 0.525]** against a threshold of ≥ 0.10 (results/dev_recheck/dev_check.json).
  - launch.sh still refuses to start unless this file says pass.
- [ ] full run: **not launched** (brief: stop at ready). `bash experiments/E-0064/code/launch.sh 2 5 7` starts the 12 registered jobs E-0064-full-{4B,2B}-{rtn8,weyl8,ef8,ef62,pace48,fp}. The layout is unchanged from exec_1 (one arm group per GPU, 300 test ids, bs 40). finalize.sh then runs `aggregate.py --full`.
- [ ] done

Estimate (unchanged): about 75 min per job and about 1.3 h of wall time, ≈ 4 GPU-h of the 8 GPU-h cap. The 4B peak at bs 40 is 15.5 / 16.5 GiB (rtn8 / ef8, measured again here). The 2B peak at bs 40 is still not measured; the bs 2 smoke peaked at 3.7 GiB.

GPU use, exec_2: smoke3 and devcheck2 ran together for about 11 min on GPUs 2, 5 and 7, about 0.55 GPU-h. Running total for E-0064 ≈ 1.45 GPU-h.

## Calls
- 2026-12-09 exec_1 (build): copied E-0063 code, then implemented (i)-(v), the scorer, the sampler, aggregate.py and the tests. Ran the sanity checks, the id check, smoke (T 0.6, superseded), smoke2, the dev re-check and the known-answer contrast. Wrote launch.sh and finalize.sh. Files changed: experiments/E-0064/{report.md, jobs.jsonl, code/*, results/*}. Nothing outside E-0064 was changed.
- 2026-12-09 exec_2 (fix round after launch_1.md): fixed issues 1-5 and reran the tests, smoke3 (12 jobs), devcheck2 (2 jobs), the known-answer contrast and score.py. Files changed:
  - code/{scorer.py, run_eval.py, aggregate.py, finalize.sh, smoke.sh, devcheck.sh, test_scorer.py, test_aggregate.py}
  - new: code/{sampler.py, test_sampler.py}
  - results/smoke/{smoke.md, tests.log, sampler_test.json, raw/*, per_unit.jsonl, outputs.jsonl, metrics.json, table.md, aggregate.log, score.json, known_answer/*}
  - results/dev_recheck/*, results/logs/E-0064-{smoke3,devcheck2}-*.log, jobs.jsonl, report.md
  
  Nothing outside E-0064 was changed. prereg.md and prereg.lock were not touched.

## exec_3 fix round (launch_2.md issue 1: boxed answer priority)
Scorer now parses the LAST number of the post-</think> text, boxed or not (scorer.last_number; same number regex as extract_answer). Tests (results/smoke/tests_scorer_exec3.log, ALL_PASS, 15 cases): boxed 17 then "the final answer is 18" -> correct; boxed 18 then "which is half of 36" -> wrong_number (ans 36, the registered convention); plus the 11 earlier cases.
Rescored saved completions from their token ids (code/rescore.py, no new generation; old rows kept as results/dev_recheck/*.exec2.jsonl):
| set | arm | correct old -> new | changed rows |
|---|---|---|---|
| smoke 4B / 2B (12 files, 2 items each) | all | unchanged (4B rtn8 0, weyl8 1, ef8 1, ef62 1, pace48 1, fp 0; 2B all 0) | 0 |
| dev re-check 4B (40) | rtn8 | 6 -> 6 | 0 |
| dev re-check 4B (40) | ef8 | 20 -> 22 | 3: idx 434 "80\%" -> 80 (wrong -> correct), idx 5629 "50\%" -> 50 (wrong -> correct), idx 1319 "\$25.00" -> "25.00" (still wrong) |
Dev gate re-applied (dev_check.py): ef8 0.55 - rtn8 0.15 = +0.40 [0.225, 0.575], only-ef8 18, only-rtn8 2, threshold 0.10: **pass**. The 2 flips come from boxed answers with a "\%" suffix that the old path left un-normalised; the last-number rule reads the number. Smoke aggregate / score.py rerun on the rescored smoke: problems [], verdict hold, 4B INCONCLUSIVE (n 2) as before. test_aggregate and test_sampler ALL_PASS on this hash; the known-answer contrast does not use the scorer (synthetic rows), unchanged.

## exec_4 fix round (launch_3.md: ".18" parsed as 18)
Code hash (exec_4, `find code -type f | sort | xargs sha256sum | sha256sum`): **026b2872a030333766fca719d44f8d67b4a69add0fc788ee830f71e640ed706c**.
exec_4 fix for launch_3.md ("My answer is .18" read as 18): scorer.py now has ONE number tokenizer (`numbers`, `last_number`, `equals_gold`): sign (not glued to a preceding word/digit), thousands commas, leading-point (.18 -> 0.18) and trailing-point (18. -> 18) decimals, a/b, LaTeX \frac/\dfrac/\tfrac, scientific (1.8e1, 1.8 \times 10^{1}), percent / currency / units skipped; credit = numeric equality with gold, tolerance 1e-6 (a zero denominator is dropped). Tests: results/smoke/tests_numbers_exec4.log (53 table-driven cases incl. every launch_1/2/3 number case, ALL_PASS), tests_scorer_exec4.log (18 token-level cases incl. .18 -> wrong_number, "18." -> correct, ALL_PASS), tests_other_exec4.log (aggregate + sampler ALL_PASS).
Rescore of saved completions (no generation; results/smoke/rescore_exec4.json, results/dev_recheck/rescore_exec4.json): smoke 12 files unchanged (4B rtn8 0, weyl8 1, ef8 1, ef62 1, pace48 1, fp 0; 2B all 0). Dev re-check 4B: rtn8 6 -> 6; ef8 20 (exec_2) -> 22 (exec_3) -> **23** (exec_4; the one new credit is idx 1319 "25.00" vs gold 25, now numerically equal). Dev gate re-applied: ef8 0.575 - rtn8 0.15 = **+0.425** [0.25, 0.60], only-ef8 19, only-rtn8 2, cap rate rtn8 0.85 / ef8 0.425, threshold 0.10: **pass**. score.py on the smoke (rerun after aggregate.py): problems [], verdict hold, lock_ok true (score.out). Known-answer contrast unchanged (synthetic rows; aggregate / score code unchanged).

## Breakdown and outputs (smoke and dev only; no verdict data)
score.py per level (smoke): win and kill flags are 0.0 on 4B (n 2), with no 2B rows (the flags carry the 4B decision only).

Per model × arm, smoke items 51 and 156:
- 4B: weyl8, ef8, ef62 and pace48 each got 1/2 (item 51). fp and rtn8 got 0/2.
- 2B: every arm got 0/2.
- Every failure is cap_open_think.
- There are no stop_open_think, no_number, wrong_number or loop cases in the smoke, no pad token in any body, and no EOS in the cap slot.

Dev (4B, 40 items):
- rtn8: 6 correct, 34 cap_open_think.
- ef8 (exec_4 scorer): 23 correct, 17 cap_open_think, 0 wrong_number (exec_2: 20 / 3).

Pairing: every arm shares fp's sampled tokens up to its first differing logit.
- 4B: rtn8 at tokens 34 / 59; weyl8, ef8 and pace48 at 34 / 42; ef62 at 34 / 25.
- 2B: between tokens 37 and 101.
- The per-item seeds therefore pair the arms under the new sampler too.

Examples (4B; signals = mean entropy / entropy over the last 256 tokens / median top1−top2 logit margin / sum log p of the sampled tokens):
- **weyl8 win**, item 51 (gold 160): 1921 tokens; signals 0.27 / 0.06 / 10.6 / −415.
  - Ends "…$$192 \text{ square feet} - 32 \text{ square feet} = 160 \text{ square feet}$$\n\n\boxed{160}<|im_end|>".
- **weyl8 loss**, item 156 (gold 21): capped with thinking still open; signals 0.67 / 0.67 / 2.88 / −2183.
  - Still deliberating at the cap: "…are generated by scripts that use "times more" to mean "multiplication".\n    *   I will assume Juice = $8$.\n\n    *   Let's write down the steps clearly.\n    *   ".
- **ef8 win**, item 51: 1445 tokens; signals 0.21 / 0.07 / 11.75 / −212. It ends with the same "\boxed{160}<|im_end|>".
- **ef8 loss**, item 156: capped; signals 0.54 / 0.70 / 3.75 / −1746.
  - It ends "…Let's check if "two times more expensive" is a specific idiom.\n    *   Dictionary: "More expensive by a factor of X" vs "X times as expensive".
- **rtn8 loss**, item 51: capped; signals 0.43 / 0.72 / 7.25 / −1379.
  - It ends "…If they were overlapping or she cut the same spot twice, the area calculation would be different (Set Theory: $A \cup B$). But in the context of making curtains, you".
- **fp loss**, item 51: capped; signals 0.48 / 0.65 / 6.25 / −1630. It is still at "Step 2: Dimensions of curtain 1: "4 foot by 6 foot".\n    Area = 24.".

In these 2 items, the wins have low late entropy (≤ 0.1) and high margins (≥ 9.9). The capped losses have late entropy ≥ 0.5 and margins of 2.9-7.3.

## Deviations from the prereg / interpretations (for the pre-launch check)
1. **Sampler mechanics** (exec_2). The distribution is HF's exactly, from the reference warpers with ties at the 20th logit kept.
   - The draw is one per-item seeded uniform per step through the inverse CDF in token-id order.
   - This is not HF's multinomial stream. The registered per-item seeding (seed 64000 + id) required replacing E-0063's batch seed in any case.
   - Batch composition (fixed item order, bs 40) is the same in every arm.
2. **Stop event** (exec_2). Only EOS 248046 stops a row and earns credit, and only before slot 4,096. A model-emitted 248044 is an ordinary token. The stop token, `eos_in_last_slot` and `n_pad_in_body` are recorded per row.
3. **An extra failure type, stop_open_think** (EOS with no preceding </think>). It is scored wrong; the prereg's four types do not cover it. The answer is parsed after the first </think>, and the count of </think> tokens is recorded.
4. **R interval convention** (exec_2). Ratios from all nonzero denominators are kept. Zero-denominator resamples count as −inf for the lower and +inf for the upper percentile. The prereg does not state a convention.
5. **Adoption.** It is not decided (locked rev 4). weyl8 − ef62 and weyl8 − pace48 (paired, 95%, from count differences) and the "EF dominated at matched bytes" flag are reported only. The phase-identity prerequisite (iv) is wired in: if it fails, the result is INCONCLUSIVE.
6. **The fp reference check is reported, not used as a gate.** It sits next to E-0054's 4B fp of 0.410 / 0.585, which came from other items and batch-seeded sampling.
7. **Model paths.**
   - 4B: /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B (not under /SSD/huggingface).
   - 2B: /SSD/huggingface/Qwen/Qwen3.5-2B.
8. **pace48 bytes.** The formula gives 6.4375 b on 4B and 6.6875 b on 2B. These are not measured.
9. The Weyl phase does not depend on the layer index, as in E-0063's table. This is needed for exact code identity.
10. Flag rows exist only on 4B units ("4B:<idx>"). Accuracy, cap and token rows are written for both models with `by: {model}`.

- 2026-12-09 exec_3 (fix round after launch_2.md): scorer.py last_number (no boxed priority); test_scorer.py +4 cases; new code/rescore.py; rescored results/smoke/raw and results/dev_recheck (rows and info.json acc; dev old rows kept as *.exec2.jsonl); reran dev_check.py, aggregate.py and score.py on the smoke. Changed: code/{scorer,test_scorer,rescore}, results/smoke/{tests_scorer_exec3.log, tests_other_exec3.log, rescore_exec3.json, score.out, aggregate.log, per_unit, metrics, outputs, table, raw/*}, results/dev_recheck/*, smoke.md, report.md. Nothing outside E-0064.

## Problems / what a fix round needs
None blocking. Open items:
- The 2B memory peak at bs 40 has not been measured; the estimate is ≤ ~60 GiB per GPU in total.
- The dev numbers moved slightly under the corrected sampler and scorer: rtn8 5 → 6 and ef8 19 → 20. The two runs use different random draws, so the moves are expected.
- 2026-12-09 exec_4 (fix round after launch_3.md): scorer.py one number tokenizer + numeric equality; new code/test_numbers.py (53 cases); test_scorer.py +3 cases; rescore.py (backup suffix .exec3, skips backups); rescored results/smoke/raw and results/dev_recheck (no generation), reran dev_check.py, aggregate.py, score.py on the smoke. Changed: code/{scorer,test_scorer,test_numbers,rescore}.py, results/smoke/{tests_numbers_exec4.log,tests_scorer_exec4.log,tests_other_exec4.log,rescore_exec4.json,score.out,score.json,aggregate.log,per_unit.jsonl,outputs.jsonl,metrics.json,table.md,smoke.md,raw/*}, results/dev_recheck/{*.jsonl,*.info.json,dev_check.json,rescore_exec4.json}, report.md. Nothing outside E-0064. No job launched.

## Cleanup
- Deleted (exec_3): results/smoke/raw/*.exec2.jsonl (old smoke rows, identical scores, ~tens of KB). Kept on purpose: results/dev_recheck/*.exec2.jsonl (old dev rows, for the old-vs-new count).
- Deleted (exec_2):
  - The synthetic raw rows of the known-answer contrast (results/smoke/known_answer/{win,kill}/raw, ~1.1 MB; regenerable with code/known_answer.py).
  - The validation test's temporary folder (results/smoke/_tmp_validate, removed by test_aggregate.py itself).
- Overwritten in place by this round's reruns: the smoke2 raw outputs and the exec_1 dev re-check outputs (same paths). Their logs remain in results/logs, and their jobs.jsonl lines are untouched.
- Kept: results/logs (all runs), results/smoke (smoke3 raw, per_unit, outputs, metrics, score.json, smoke.md, sanity, ids_check, tests.log, sampler_test.json, and known_answer metrics and scores), and results/dev_recheck (launch.sh's start condition).
- No processes are left; all 14 jobs ended with rc 0. GPUs 2, 5 and 7 are free. Nothing was created outside E-0064, and no code/__pycache__ exists.
- Deleted (exec_4): results/smoke/raw/*.exec3.jsonl (old smoke rows, identical scores). Kept: results/dev_recheck/*.exec2.jsonl and *.exec3.jsonl (old dev rows for the old-vs-new counts).

## exec_5 fix round (launch_4.md: 4 scorer issues) — CURRENT, code hash **8da834d2da42268f7437364e17e58f90699c67f8c08efd4849ff091869c2feb4**
Details, tests and the branch table: results/smoke/smoke.md (top section). Summary: sign kept across a currency prefix (-$18 = -18); an undefined / unparsable final numeric token keeps its position and the item is wrong_number (no fallback); equality is exact Fraction (no tolerance, no float; 1e400 vs 18 -> wrong_number). Tests: 78 number cases + token-level cases + aggregate / sampler ALL_PASS.
Real-output branch counts (115 closed-think completions, 2,955 numeric tokens; E-0063 dev 6 arms, E-0064 smoke + dev re-check): final token currency 6, percent 3, LaTeX frac 1, sign 1, fraction / leading point / scientific / undefined 0; anywhere in the span currency 588, LaTeX 38, percent 35, sign 11, fraction 4, others 0. Old vs new scorer disagree on 0 of 115 completions. Rescore: smoke unchanged, dev rtn8 6, ef8 23 (0 changed rows); dev gate +0.425 [0.25, 0.60] pass. score.py on the smoke: problems [], hold, lock_ok true. Nothing launched; no job ran (no GPU needed).
- 2026-12-09 exec_5 (fix round after launch_4.md): scorer.py (currency sign, None-valued tokens, exact equality); test_numbers.py (+25 cases, one expectation flipped), test_scorer.py (+4); new code/branch_count.py and code/scorer_exec4.py (frozen exec_4 scorer, used only by branch_count.py for the old/new comparison); rescored results/smoke/raw and results/dev_recheck (no generation); reran dev_check.py, aggregate.py, score.py. Changed: code/{scorer,test_numbers,test_scorer}.py, code/{branch_count,scorer_exec4}.py (new), results/smoke/{smoke.md,tests_*_exec5.log,rescore_exec5.json,branch_count_exec5.json,score.out,score.json,aggregate.log,per_unit.jsonl,outputs.jsonl,metrics.json,table.md,raw/*}, results/dev_recheck/{*.jsonl,*.info.json,dev_check.json,rescore_exec5.json,*.exec3.jsonl}, report.md. Nothing outside E-0064.
- Cleanup (exec_5): deleted results/smoke/raw/*.exec3.jsonl (old smoke rows, identical scores). No processes, no temp files, no __pycache__ left.

## Score (PI, 13:20): HOLD (computed hold; audit_1 pass, auditor hold)
4B (decides): R = 0.802 [0.631, 1.011] (Weyl recovers 73 of EF-8's 91 extra correct over RTN-8); recovery thresholds met,
cap rule NOT met (weyl8 cap 0.580 vs ef8 0.513 + 0.05: 20 excess caps vs 15 allowed) -> HOLD. Parser sensitivity
(audit_1): item 1001 "2:00 pm" (gold 2) scored wrong for 4B EF-8; crediting it gives R = 0.7935, decision unchanged.
2B (secondary): R = 0.125 [-0.098, 0.333] (KILL-level) but FP itself caps on 83% at 4,096 (protocol blocker, E-0066).

## Breakdown and outputs
| model | rtn8 | weyl8 | ef8 (24.4 b) | ef62 (8.4 b) | pace48 (formula 6.4-6.7 b) | fp |
|---|---|---|---|---|---|---|
| 4B acc / cap | .177 / .82 | .420 / .58 | .480 / .51 | .107 / .89 | .427 / .57 | .470 / .53 |
| 2B acc / cap | .033 / .97 | .050 / .95 | .167 / .83 | .010 / .99 | .110 / .89 | .167 / .83 |
- Failure type: almost every wrong answer is cap_open_think (thinking not finished at 4,096); wrong_number <= 2 per arm.
  The arms differ in whether the model terminates, not in final arithmetic.
- Signals: entropy and top-2 margin separate correct from wrong in every arm (4B margin ~8.5 vs ~4); RTN-8 / EF-6+2
  raise repeat ratio (0.13 vs 0.08-0.09 at 4B), i.e. looping-like continuation.
- EF at matched bytes (ef62) is below RTN-8 on both models: EF's benefit needs the 16-bit residual (24 b total).
- PACE48 equals Weyl-8 on 4B (-0.007 [-0.07, 0.06]) and beats it on 2B (+0.06 [0.02, 0.10]) at fewer formula bytes.
- No arm's resident bytes are verified in a packed live cache (PACE formula; all arms hold a dequantized float state).
