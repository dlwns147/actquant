status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0085

**Two jobs run on gs15 GPUs 6 and 7; no full-run result yet.** Estimate from the first 8 minutes: 45-60 min per arm, about 3 h wall and 6 GPU-h
in all (hard limit: 3 h per arm, so 18 GPU-h). Sanity and smoke passed.

| run id | pid | GPU | arms, in order (each: 100 MATH, then 100 long without thinking, then 100 long with thinking) |
|---|---|---|---|
| E-0085-full-g6 | 461634 | 6 | fp16, w4kv3, knap5.155 |
| E-0085-full-g7 | 461652 | 7 | w4kv4, w4kv2, grid5.155 |

Next call: when both jobs have an end line in jobs.jsonl, finalize.sh has run by itself.
- If `results/finalize.done` exists: read `results/tables.md` and `results/examples.md`, fill "Breakdown and outputs", set `status: done`.
- If not: read `results/finalize.log`, then run `bash code/finalize.sh` (exit 2 = a job is not done, exit 4 = a cell is short).
- To resume a dead job: launch.sh skips finished items, but give the jobs new run ids there and in finalize.sh.

Code hash (code/): ef6cefb09bf9078a. Raw rows: /SSD/actquant_rloop/E-0085/raw (outside the project root, expected 30-50 MB).

## Milestones
- [x] code written: code/{engine85,run85,tasks85,prep85,finalize85,sanity85,known_answer}.py, job / launch / finalize / env.sh
- [x] sanity test: 10 stored E-0062 outputs; its own generate path repeats 10 of 10, the new engine 9 of 10 (the miss is an exact top-1 tie)
- [x] smoke: 6 arms x 5 cells x 2 items through the scorer (results/smoke/smoke.md, tables.md)
- [x] full run launched
- [ ] done

## Breakdown and outputs
Pending. The smoke has 2 items per cell and decides nothing. What it shows about the measurement itself:
- One smoke MATH problem (train, level 5) used the full 16,384 tokens in fp16, so cap hits are not only a quantization effect.
- Without thinking, the knapsack hit the 60 / 100-token cap on 4 of 4 long items and the grid on 2 of 4, 3 of those 6 after a correct answer.
  Read the cap rate there together with the types cap_correct / cap_wrong.
- Seconds per item in results/smoke/tables.md come from batches of 2-4, some on a shared GPU. Use the full run's table instead.

## Deviations from the prereg and brief
1. **Sanity arm.** The brief asks for W4 + KV4 against stored E-0062 outputs, but E-0062 stored no such arm (only fp16, knapsack and band draws).
   Its knapsack rows at 5.155 GiB were used instead; they also cover mixed bits, mixed groups and pruning.
2. **New decode engine.** Batch-1 decoding was estimated at over 20 GPU-h. Prefill is E-0062's path (batch 1, its cache class); decoding is a new batched
   forward that applies the same KIVI and pruning rules per row (code/engine85.py). Batches: 24 for MATH, 10 for long input.
3. **fp16 arm** has no KV quantization at all. E-0062's fp16 passed K and V through a 16-bit quantizer, so the two differ slightly.
4. **W4 + KV4 / 3 / 2** use group 128 for K and V, residual 128, sink 8, rotated, no pruning. They are not matched in memory to the two 5.155 GiB picks
   (W4 + KV4 is 6.38 GiB by the project's formula).
5. **Prompts.** Without thinking, E-0083's answer prefix opens the assistant turn and decoding is greedy. With thinking there is no prefix and the
   sampler is Qwen3-8B's (T 0.6, top-p 0.95, top-k 20). The two endpoints therefore differ in more than thinking.
6. **Long-task scores with thinking** use the text after `</think>`; a run that never closes its thinking scores 0.
7. Long items use new seeds (85020, 85050), so they do not overlap E-0083's. MATH: 100 of 2,156 eligible level 4-5 problems, seed 85085.
8. The full run was launched in this call, as the brief says, without the kit's pre-launch code check.

## Problems / what a fix round needs
- scripts/score.py reports "no predictions block": expected, since the prereg is a measurement. The tables come from code/finalize85.py.
- E-0085-smoke-knap shows rc 143 in jobs.jsonl: I stopped it by pid once E-0085-smoke-g6 had finished the same items.

## Calls
- 2026-12-10 exec_1: wrote the code, ran sanity and smoke, launched the full run. Files: experiments/E-0085/{code, results, jobs.jsonl, report.md} and
  /SSD/actquant_rloop/E-0085/raw. No other file changed.

## Cleanup
- Deleted: the scratch benchmark script and the sanity job's scratch folder.
- Kept: results/smoke/ (cited), results/items/ (the item ids; these must never enter a verdict set), results/logs/.
