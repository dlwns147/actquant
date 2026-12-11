# E-0013 exec report (iteration 38, S7, attempt 2) — interim, status: running (pilot stage)

## Summary
E-0013 asks how many configurations drawn uniformly from all memory-feasible compression allocations of Qwen3-8B at 16K context match or beat the knapsack baseline on fresh six-task items, at memory budgets of 5.155 and 5.762 GiB. Attempt 1 (iteration 26; its report is in `attempts/attempt-1/exec_report.md`) stopped at sanity test 3. That test is a token-for-token replay of the archived knapsack run on 20 archived items. Two of three json_kv items gave different tokens after the scored answer, although the score, the prompt hash and the token count all matched. This attempt first tries to remove that failure. No main-sample scoring has been done, and no lock has been written.

## Cause identified for the replay mismatch (code reading, not yet tested)
The archived knapsack run (`save/awq_table/2611101700_Qwen3-8B_..._finals/m_helmet200_a100/helmet_7_len16384`, whose `meta.json` gives `w_method: ["awq"]` and `seed: 0`) was produced by `correlation.py --mode eval --helmet`. That command builds its benchmark model with `LlamaEvaluator(method w=['awq'])`, so `evaluator.sample` calls `get_quantized_model` and runs AWQ online for the architecture. The attempt-1 scorer (`code/e0013_score.py`) used `w_method ['awq_table']` instead. That path applies table-looked-up AWQ scales and clips onto an FP16 master model. The generation loop (`utils/helmet.pred_helmet`) is identical in both. The two weight-build paths are the only material difference found so far. The divergent tokens all fall inside a hallucinated follow-on "Key: <uuid>" after the answer, where the candidate hex digits have close logits. A small weight difference could therefore flip them without changing the score.

## What this attempt runs
- New scorer `code/e0013_score2.py` (also at `search/tests/rloop/e0013_score2.py`, a new file). It is `e0013_score.py` plus two options:
  - `--w_method awq`, which reproduces correlation.py's benchmark evaluator (datasets=[], seqlen 2048, min_seqlen 0, loss cross_entropy, w=['awq']);
  - `--seed`, which calls `set_seed(0)` first, as correlation.py does.
  With the defaults (`--w_method awq_table`), it behaves exactly like `e0013_score.py`.
- Sanity test 3 at full size: the knapsack at 5.155 GiB (finals idx 7) is replayed on 20 archived HELMET-200 items (4 json_kv, 4 kilt_nq, 3 each of kilt_triviaqa, kilt_hotpotqa, icl_banking77 and icl_clinic150) through the online-AWQ path.

Command (from the repository root):
```
python -m rloop --root <rloop> job --exp E-0013 --gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60 -- \
  bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps <hub 0.30.2 wheel> <transformers 4.51.3 wheel> && \
  python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --replay 20 --out /NAS/SJ/actquant/rloop/experiments/E-0013/results/replay_awq"
```
SLURM job 1711331 on A100-80GB node n59. Its log is `results/jobs/20261203-190214_92e80f_cpu_job.log`.

## Next steps (depend on the replay)
- **20/20 token match:** the scorer switches to `--w_method awq` for every arm. Then run the smoke test, the timing pilot (whose c_load now includes the roughly 8-minute online AWQ), the ladder, the lock and the main runs, as the prereg specifies.
- **Mismatch persists:** sanity test 3 cannot be passed even by the archive's own code path. The prereg cannot be run as written, so the result is reported as infeasible.


## Update (continuation call): sanity test 3 PASSED
SLURM job 1711331 (A100-80GB, rc 0, 2192 s, 0.61 GPU-h measured) replayed the knapsack at 5.155 GiB on 20 archived HELMET-200 items through the online-AWQ path (`--w_method awq --seed 0`). All 20 items match the stored run on all three checks: prompt sha256, generated-token count, and output text. Mean score is 0.750 over the 20 items. Online AWQ plus model build took 572 s for this configuration, and generating the 20 items took 55 s. Rows are in `results/replay_awq/knap7.jsonl`, timing is in `results/replay_awq/timing_x.json`, and the log is `results/jobs/20261203-190214_92e80f_cpu_job.log`. Online AWQ does not depend on the global RNG state, because its calibration set is pileval with fixed shuffle seed 42 (`search/quant/awq.py`). Scoring several configurations in one job therefore gives the same weights as scoring each one alone.

**Consequence:** every arm (draws and knapsack) is now scored with `e0013_score2.py --w_method awq --seed 0`.

## Now running (detached chain `code/run_pilot_chain.sh`, log `results/logs/pilot_chain.nohup`)
1. Panel prep on CPU (`e0013_prep.py`, max_m 100) writes `results/panel/` (frozen hash split and panel items; at least 2/3 of each task's fresh clusters stay reserved).
2. Pilot draws on CPU with pilot seed 9001 (one draw per budget, excluded from all counts). The draws go to `results/draws/draws_pilot_{5.155,5.762}.json`. The 4-run pilot config list `results/draws/cfgs_pilot4.json` holds knap7 (5.155 GiB), knap13 (5.762 GiB) and the two pilot draws.
3. Smoke test on A100: the knapsack at 5.155 GiB, 1 panel item per task, output in `results/smoke/`.
4. Timing pilot on A100: the 4 runs at m = 10 clusters per task, output in `results/pilot/`. This gives c_load (the `t_sample_s` per config plus a share of the job setup) and c_item.

After the pilot: projection T(n, m), the ladder choice, main seeds, `lock.json`, then the main runs, as the prereg specifies.

New helper file outside the experiment: `search/tests/rloop/e0013_mkcfgs.py`. It builds a config list from the knapsack finals rows and the draw files, and does file manipulation only.

## Reused from attempt 1 (jobs finished with rc 0 and complete logs)
- `results/frame/` (frame job 1701990): the frame, component costs, N_b bounds, the sampler uniformity test (pass) and the byte-formula test (pass).
- `results/fresh/` (fresh-key job 1701973): fresh cluster keys of the six tasks.

## Deviations so far
1. The sampler (floor-DP plus exact rejection) and the identity canonical map are carried over from attempt 1. The reasons are in that attempt's report.
2. Pending the replay result: the scorer may switch from the AWQ table to online AWQ, so that its weights match the archive's.

Compute so far in this attempt: one A100 job, in progress.
