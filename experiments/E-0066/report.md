status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0066

**State (exec_1, 2026-12-09):** smoke passed; the full run (7 detached jobs) is running on GPUs 0, 1, 3, 4, 6.
Nothing re-invokes the executor: when every `E-0066-full-*` end line is in jobs.jsonl, run
`bash experiments/E-0066/code/finalize.sh` (CPU, a few minutes), then
`python scripts/score.py experiments/E-0066 --out experiments/E-0066/verdict.json`, and read results/tables.md
(per arm x cap table, paired gaps, decision rows). Thinking-mode numbers are not in yet; non-thinking (all 7 configs
finished 11:41 UTC) is below as an interim reading (results/interim_nothink/, same finalize code).
ETA of the thinking runs (decode rate from KV growth at 11:46 UTC: 2B ~31 steps/s, 4B ~23 steps/s at short context,
slower as context grows; 2 batches x up to 32,768 steps): about 12:45-13:30 UTC. Estimated total ~6-8 GPU-h (cap 10).

Run ids (jobs.jsonl): E-0066-full-4B-bf16-sample (GPU 0), E-0066-full-4B-bf16-greedy (GPU 1),
E-0066-full-2B-bf16-sample + E-0066-full-2B-bf16-greedy (GPU 3), E-0066-full-2B-w3-sample + E-0066-full-2B-kv2-sample
(GPU 4), E-0066-full-2B-rtn8-sample (GPU 6). Each job: nothink (max_new 1024) then think (max_new 32768), bs 50, 2 batches.
Code hash 039f1d5f2c58fa74fa17b1b46e5be73eb62a21922613d9a3688b92c77bc7e111.

## Milestones
- [x] code written (code/run66.py runner, score66.py, items66.py, finalize66.py, sanity66.py, env.sh, job.sh, configs.sh, smoke.sh, launch.sh, finalize.sh)
- [x] sanity test: truncation identity 0 / 0 differing tokens (2B bf16 and 2B kv2, 1024 vs 2048 run), prompts as expected (results/smoke/sanity.json)
- [x] smoke through the production scorer (2 items x 7 configs x 2 modes; per_unit.jsonl written; score.py runs: verdict "none", only problem "no predictions block" — feasibility prereg) — results/smoke/smoke.md
- [x] full run launched (run ids above)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Design as run (from the prereg; choices the prereg leaves open are marked *)
- Items*: 100 GSM8K TRAIN ids = E-0063's 40 dev ids + 60 more drawn with Random(66000) from the other train ids
  (results/items.json, code/items66.py). No test item is read.
- Scorer: E-0064 scorer.score_ids unchanged (</think>, then EOS strictly before the cap, last number after </think>).
  Non-thinking*: the template puts an empty `<think></think>` in the prompt, so the generation is scored with a virtual
  </think> before it (EOS before the cap, last number of the answer); cap failures typed `cap_nothink`.
- Caps: thinking 4K / 8K / 16K / 32K from one 32,768-token run per config, lower caps by truncation (validated in the
  sanity test: identical tokens); non-thinking cap 1,024.
- Configs: 4B BF16 sample + greedy; 2B BF16 sample + greedy; 2B W3 / KV2 / S8-RTN sample. *Each 2B quantized cell
  changes one factor, the others BF16: W3 = E-0061 r2 AWQ+GPTQ W3 g128 file (gates BF16), KV and state BF16; KV2 =
  E-0061 KIVI (Sess61 kv=2, after every forward), W and state BF16; S8-RTN = E-0064 arms.StateArm('rtn8') at every
  GDN state store, W and KV BF16. (E-0061's W3 / KV2 cells carried an S8EF state; here the state is BF16.)
- Sampler: E-0064 SeededSampler (T 1.0, top_p 0.95, top_k 20, seed 64000 + item); greedy = argmax (BF16 only).
- Loop: 8-gram repeat ratio of the kept ids > 0.5 (E-0063 / E-0064). Tokens to </think>: median of the </think>
  position over items that closed thinking within the cap (closed fraction reported next to it).
- Wall-clock: a per-step clock inside generate; the cost of a cap c = sum over the 2 batches of the clock at step
  min(c, steps). GPU-h per 300 items x arm = 3 x that. GPU 3 and GPU 4 host 2 jobs each (co-tenant timing).
- Paired gaps: each 2B quantized cell − 2B BF16 sample, and BF16 greedy − BF16 sample, at the same mode and cap;
  SE = sd(d)/√n, 95% CI paired bootstrap (10,000, seed 66001), z = gap / SE.
- Decision (code/finalize66.py): the smallest thinking cap at which BF16 (sample) caps ≤ 10% of items, all three 2B
  gaps |gap| ≥ 2 SE there, and 6 arms x 300 items ≤ 64 GPU-h (using the slowest measured sample arm at that cap);
  else non-thinking. Reported two ways*: BF16 = 2B only, and BF16 = both 2B and 4B.

## Calls
- 2026-12-09 · exec_1 · wrote code, ran smoke (9 jobs, rc 0) + sanity, finalized the smoke, launched the full run (7 jobs). Files: experiments/E-0066/{report.md, jobs.jsonl, code/*, results/items.json, results/smoke/*, results/logs/*}. Nothing outside E-0066 changed.

## Breakdown and outputs
Thinking caps 4K-32K: pending (finalize.sh). **Interim, non-thinking mode, cap 1,024, 100 TRAIN items** (results/interim_nothink/tables.md):

| group | acc | cap rate | loop rate | median tokens | margin med (mean over items) | entropy |
|---|---|---|---|---|---|---|
| 2B bf16 sample | 0.61 | 0.22 | 0.00 | 454 | 7.05 | 0.315 |
| 2B bf16 greedy | 0.79 | 0.14 | 0.00 | 399 | 7.99 | 0.243 |
| 2B kv2 sample | 0.62 | 0.24 | 0.00 | 470 | 6.33 | 0.364 |
| 2B rtn8 sample | 0.57 | 0.33 | 0.00 | 546 | 6.22 | 0.368 |
| 2B w3 sample | 0.03 | 0.83 | 0.20 | 1024 | 3.99 | 0.666 |
| 4B bf16 sample | 0.87 | 0.10 | 0.00 | 392 | 10.81 | 0.152 |
| 4B bf16 greedy | 0.93 | 0.05 | 0.00 | 374 | 11.05 | 0.146 |

Paired gaps vs bf16 sample (same 100 items): 2B w3 −0.58 (SE 0.050, CI [−0.68, −0.48], z −11.7, 0 / 58 arm-only /
ref-only correct); 2B kv2 +0.01 (SE 0.052, [−0.09, +0.11], z +0.19, 14 / 13); 2B rtn8 −0.04 (SE 0.051, [−0.14, +0.06],
z −0.78, 11 / 15); 2B greedy − sample +0.18 (SE 0.050, [+0.08, +0.28], 23 / 5); 4B greedy − sample +0.06 (SE 0.024, 6 / 0).
Failure types: 2B bf16 sample cap 22, wrong 17; w3 cap 63 + cap-with-loop 20, wrong 14; rtn8 cap 33, wrong 10; kv2 cap
24, wrong 14; 4B sample cap 10, wrong 3.
Outputs read: the 22 capped 2B BF16 non-thinking answers are not loops (8-gram repeat ratio 0.02-0.10); they are long
re-checking answers, e.g. item 750 (gold 48) ends "...Why are the results different ($4 vs $2)? Let's re-read the first
calculation. Method A: ... 1 crayon costs $2/24$." at the 1,024 cap. W3 capped answers repeat re-reading, e.g. item 156
(repeat ratio 0.30): "...This seems to imply the cost of the sandwich and juice. * Let's re-read the sentence "The bottle
of milk cost was 75% of the total cost of the sandwich and juice."".
Facts for the decision (not yet applied, thinking caps missing): at non-thinking 1K, 2B BF16 sample caps on 22% (> 10%),
4B BF16 sample on 10%; only the W3 gap is ≥ 2 SE (KV2, RTN8 are not).

## Deviations from the prereg
- None in units, arms, sampler or caps. Open choices listed with * above (item draw, single-factor cells, non-thinking
  scoring, decision reading for "BF16"). They do not change what the decision compares.

## Problems / what a fix round needs
- Expected duration (from the smoke step rate, not measured at bs 50): roughly 1-2 h per job; GPU-h estimate ~7-9 for the
  5 GPUs (cap 10). If a job ends failed (e.g. OOM at long context: 4B bs 50 at 32K needs ~52 GiB KV), relaunch that config alone with `--bs 25`.

## Cleanup
- Deleted: nothing (no temporary files were created outside results/; no __pycache__ written).
- Left on purpose: results/smoke/ (cited by smoke.md), results/full/raw/ (being written by the running jobs), results/logs/,
  results/interim_nothink/ (symlinks to the full-run nothink files + the interim tables cited above; may be deleted after
  finalize.sh).

## Result (PI, 13:50; finalize ok; full tables: results/tables.md, examples: results/examples.md)
- No thinking cap meets "BF16 caps <= 10%": 2B sample caps 0.78 / 0.71 / 0.54 / 0.33 at 4K / 8K / 16K / 32K; 4B sample 0.64 /
  0.31 / 0.18 / 0.12. Greedy thinking loops (2B greedy stuck at 0.15 with 85% looping caps at every cap; 4B greedy 0.55 at 32K).
- Registered rule -> non-thinking mode (1K cap): 2B BF16 greedy 0.79 (cap 0.14), sample 0.61; 4B greedy 0.93, sample 0.87.
- Quantized gaps (2B, sampled, paired vs BF16, n=100):
  | cell | nothink 1K | think 4K | 8K | 16K | 32K |
  |---|---|---|---|---|---|
  | KV2 | +0.01 (SE .05) | -0.16 | -0.20 | -0.28 | -0.33 |
  | S8 RTN state | -0.04 | -0.21 | -0.28 | -0.44 | -0.63 |
  | W3 | -0.58 | -0.21 | -0.28 | -0.45 | -0.66 |
  KV2 and S8-RTN cost nothing measurable on short answers (~400-550 tokens) but grow with generation length; W3 breaks
  both. S8-RTN at 32K: 73% of runs loop; W3 loops at every cap (84-98%).
- Cost per 300 items x 6 arms: nothink 0.5 GPU-h; think 16K ~12 GPU-h; think 32K ~35 GPU-h.
