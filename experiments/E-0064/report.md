status: ready          # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0064: Weyl-8 vs EF-8 recovery on GDN integer states (C-0151). Build round, ready for the pre-launch check

Code hash: **c73ac9c99f241c45f2af50b28850f22df3248c216de40e590c67dce3900a36d9**. Built against the **locked prereg rev 4**
(sha256 a1362d2a…, prereg.lock matches; score.py lock_ok true). The brief was written for rev 1. Where the two differ, the locked
text was followed: sampler T 1.0 with seed 64000 + id; adoption not decided; dev re-check (v); phase identity is a verdict
prerequisite. Nothing ran on the 300 verdict ids. The id check read the ids only.

## Milestones
- [x] code written. All files are in code/:
  - env.sh, job.sh
  - arms.py: E-0063 arms, plus a counter-hash Weyl phase with no table (iv)
  - items.py: test/train loader (i)
  - scorer.py: token-id completion scorer (iii)
  - run_eval.py: production runner with the per-item seeded sampler
  - aggregate.py: the registered 4B rule (ii)
  - ids_check.py: 300-id check
  - sanity.py, known_answer.py
  - dev_check.py, devcheck.sh: prereg (v)
  - test_scorer.py, test_aggregate.py
  - smoke.sh, launch.sh, finalize.sh
  
  E-0063's run_dev.py, finalize.py, items12.py and state_stats.py were not carried over.
- [x] sanity PASS. Details and the expected / actual / tolerance table are in results/smoke/smoke.md, sanity.json, ids_check.json and tests.log:
  - rtn8 equals hybridquant exactly.
  - Pack/unpack round trip is exact for rtn8, weyl8, ef8 and ef62 on both head counts, at 8.375 / 8.375 / 24.375 / 8.375 b.
  - Known-answer erasure test: RTN 20.000 steps, Weyl 1.228 (difference +18.77).
  - **(iv) The counter-hash phase gives the same codes as E-0063's table** at every store of every GDN layer on item train:51 (4B: 1560 stores; 2B: 1170). Logits differ by 0, and no phase tensor persists between stores.
  - The fp hook equals no hook (0). The store-point state is float32.
  - Loader: test[0] is the ducks question with gold 18.
  - 300 ids: equal to a fresh re-draw (seed 63063, pool 1119), with 0 overlap with E-0054 and E-0061.
  - Constructed tests: all 9 scorer cases and all 8 aggregate outcomes pass (WIN, KILL, HOLD, INCONCLUSIVE, cap rule, phase-fail).
- [x] smoke through the production scorer: 2 train items × 6 arms × 2 models (E-0064-smoke2-*, 12 jobs, all rc 0).
  per_unit.jsonl and metrics.json are written. `score.py --results results/smoke`: hold, **problems []**, lock_ok true. Both the win and kill rows show values (0.0, n 2).
- [x] known-answer contrast, end to end on synthetic data (aggregate.py → score.py):
  - Expected R = +0.9333, computed 0.9333 [0.876, 0.978] → WIN → score.py promote.
  - Expected R = 0.0556, computed 0.0556 [0.012, 0.109] → KILL → score.py kill.
- [x] **prereg (v) dev re-check passes**: on 40 E-0063 train dev items (4B, registered sampler and scorer), rtn8 got 5/40 and ef8 got 19/40. ef8 − rtn8 = **+0.35 [0.175, 0.50]**, against a threshold of ≥ 0.10 (results/dev_recheck/dev_check.json). launch.sh refuses to start unless this file says pass.
- [ ] full run: **not launched** (brief: stop at ready). `bash experiments/E-0064/code/launch.sh 2 5 7` starts the 12 registered jobs (E-0064-full-{4B,2B}-{rtn8,weyl8,ef8,ef62,pace48,fp}).
  - GPU allocation: one arm group per GPU (2: rtn8 + weyl8; 5: ef8 + ef62; 7: pace48 + fp), each for 4B and 2B, so 4 concurrent jobs per GPU.
  - Each job runs 300 test ids, bs 40, 8 batches.
  - launch.sh first checks dev_check pass and that each GPU has < 1 GiB in use.
  - After the run, finalize.sh needs all 12 jobs done. It then writes results/{per_unit,outputs,metrics}.json(l) and finalize.done. aggregate.py writes finalize.done only if every model × arm covers exactly the 300 ids.
- [ ] done

**Estimate for the full run:**
- Measured: 529-585 s per 4096-step batch of 40 for 4B, with co-tenants. That gives about 8 × 560 s ≈ 75 min per job, and all 12 jobs run at once, so about 1.3 h of wall time, ≈ 4 GPU-h of the 8 GPU-h cap.
- Co-tenant peak per GPU: 4B at bs 40 measured 15.4 / 16.4 GiB (rtn8 / ef8), and E-0063 measured ef62 at 17.5. 2B at bs 40 has not been measured; the 2B smoke at bs 2 peaked at 3.7 GiB. Estimated total ≤ ~60 GiB of 96.

GPU use this call: about 0.02 for sanity, about 0.6 GPU-h for the 2 smokes, and 0.3 for the dev re-check (GPUs 2, 5, 7). Total ≈ 0.9 GPU-h.

## Calls
- 2026-12-09 exec_1 (build): copied E-0063 code, then implemented (i)-(v), the scorer, the sampler, aggregate.py and the tests. Ran the sanity checks, the id check, smoke (T 0.6, superseded), smoke2, the dev re-check and the known-answer contrast. Wrote launch.sh and finalize.sh. Files changed: experiments/E-0064/{report.md, jobs.jsonl, code/*, results/*}. Nothing outside E-0064 was changed. E-0063 and E-0054 files were only read.

## Breakdown and outputs (smoke only; no verdict data)
score.py per level: win/kill flags 0.0 on 4B (n 2), with no 2B rows (the flags carry the 4B decision only). Per model × arm on train items 51 and 156:
- 4B: fp 1/2, ef8 1/2. rtn8, weyl8, ef62 and pace48 got 0/2.
- 2B: every arm got 0/2.
- Failure types: every failure was cap_open_think (one 2B pace48 item also had +loop). There were no stop_open_think, no_number or wrong_number cases. Every stop was <|im_end|>.

Pairing: each arm sampled the same tokens as fp up to its first differing logit, at tokens 16-195 (pace48 diverged at token 0 on item 51). This shows the per-item seed pairs the arms.

Examples (4B; signals = mean entropy / median top1−top2 logit margin / sum log p of the sampled tokens):
- ef8 win, item 51 (gold 160): 3169 tokens, entropy 0.29, margin 9.00, log p −751. It ends "…= 160 \text{ square feet}$$\n\n\boxed{160}<|im_end|>".
- weyl8 loss, item 51: capped with thinking still open, 4096 tokens, entropy 0.55 (last 256 tokens: 0.48), margin 5.75, log p −1744. It ends "*   Yes, square feet.\n    *   Okay.\n    *   Ready to output.\n\n   ", so it reached the answer but did not close </think> within the cap.
- rtn8 loss, item 51: capped, entropy 0.44, margin 7.50, ending "The answer is 160.\n\n    Let's double-check…". This is a correct number inside unfinished thinking, which the scorer marks wrong.
- fp win, item 51: 1448 tokens, entropy 0.18, margin 11.88. fp loss, item 156 (gold 21): capped, entropy 0.60, margin 3.38.
- weyl8 loss, item 156: entropy 0.71 (last 256 tokens: 0.82), margin 2.50, still deliberating "…the answer is 21. The prompt asks me to 'reason step by step'…" when it hit the cap.

## Deviations from the prereg / interpretations (for the pre-launch check)
1. **Sampler mechanics.** Each item has a CPU torch.Generator seeded 64000 + id that draws 20 uniforms per decode step. The token is sampled by Gumbel-max over the candidates kept after temperature 1.0, top-k 20 and top-p 0.95 (HF order and top-p rule), then forced through generate()'s greedy step.
   - This matches the registered distribution, and an item's draws are independent of its batch and arm.
   - It is not HF's multinomial stream.
   - Top-k ties at rank 20 are not kept (HF keeps them).
   - Batch composition (fixed item order, bs 40) is the same in every arm.
2. **Stop event.** Both <|im_end|> (eos) and a model-emitted <|endoftext|> (pad) count as the stop. The stop token is recorded per row.
3. **An extra failure type, stop_open_think** (a stop with no preceding </think>). It is scored wrong, and the prereg's four types do not cover it. The answer is parsed from the text after the *first* </think>, and the count of </think> tokens is recorded.
4. **When R is undefined.** In a bootstrap resample with acc_ef8 − acc_rtn8 ≤ 0, R has no value. Its interval is computed over the resamples where R is defined. If more than 2.5% of resamples are undefined, the interval becomes (−inf, inf), so neither WIN nor KILL can be met. The prereg does not say how to handle this case.
5. **Adoption.** The brief asked for adoption-rule tests, but the locked rev 4 removed adoption. aggregate.py reports weyl8 − ef62 and weyl8 − pace48 (paired, 95%) and the "EF dominated at matched bytes" flag only. The phase-identity prerequisite (iv) is wired in: if sanity.json H fails, the decision is INCONCLUSIVE.
6. **The fp reference check is reported, not used as a gate.** metrics.json shows fp accuracy and its interval next to E-0054's 4B fp of 0.410 (capped = wrong) and 0.585 (stored). E-0054 used other items and batch-seeded sampling, so the comparison is not like for like.
7. **Model paths.** 4B comes from /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B (the E-0063 path; it is not under /SSD/huggingface). 2B comes from /SSD/huggingface/Qwen/Qwen3.5-2B.
8. **pace48 bytes on 2B.** The formula gives **6.6875** b on 2B, against 6.4375 on 4B, because the calibration picks different heads. These remain formula bytes, not measured.
9. The Weyl phase does not depend on the layer index (neither did E-0063's table). This is needed for exact code identity.
10. The flag rows are written only on 4B units (unit ids "4B:<idx>"). Accuracy, cap and token rows are written for both models with `by: {model}`.

## Problems / what a fix round needs
None blocking. One open item: the 2B memory peak at bs 40 has not been measured; the estimate is ≤ 60 GiB per GPU in total.

## Cleanup
- Deleted:
  - The outputs of the superseded first smoke (results/smoke/raw, per_unit, outputs, metrics, table, aggregate.log, score.json; ~1 MB).
  - The synthetic raw rows of the known-answer contrast (regenerable with code/known_answer.py; ~1 MB).
  - code/__pycache__.
- Kept:
  - results/logs. All smoke, smoke2 and devcheck logs are referenced in jobs.jsonl.
  - results/smoke: smoke2 raw, per_unit, metrics, outputs, score.json, smoke.md, sanity, ids_check, tests.log, and the known_answer metrics and scores.
  - results/dev_recheck: the start condition for launch.sh.
- No processes are left. GPUs 2, 5 and 7 are free. Nothing was created outside E-0064. Total size is ~6 MB.
