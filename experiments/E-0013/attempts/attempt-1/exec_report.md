# E-0013 exec report: uniform feasible sample versus knapsack on a frozen fresh six-task panel (iteration 26, S7)

## Summary
E-0013 asks how many configurations drawn uniformly from all memory-feasible compression allocations match or beat the knapsack, on fresh items, at 5.155 and 5.762 GiB. The prereg makes four known-answer tests mandatory before any main-sample scoring and says any failure gives outcome I. Two tests passed: the sampler's uniformity test, and a check that the frame's byte formula equals the project's `get_net_info` memory. **Sanity test 3, the archived token-for-token replay, failed.** On the first archived json_kv items, the current scorer reproduces the prompt hash, the generated-token count and the score of the stored knapsack run. In 2 of 3 items, though, it produces different tokens after the scored answer. The difference is deterministic (identical across three repeats in one job) and does not depend on logit capture. I could not fix it inside this phase, so execution **stopped before the timing pilot and before any main-sample scoring**. Outcome: I (sanity failure) for both C-0038 and C-0046. No claim status changes. GPU use is about 1.05 A100/L40S GPU-hours of the 64-hour cap. Interpretation is left to S8.

**Question.** On a frozen fresh six-task panel, how many uniformly sampled memory-feasible configurations match or beat the knapsack at 5.155 and 5.762 GiB, and is that count robust to item resampling?

## What was built (all new files, `search/tests/rloop/`, copied to `code/`)
| file | role |
|---|---|
| `e0013_frame.py` | Sampling frame and exact uniform sampler. Legal choices come from the stage-2 search (`tests/elite_search.py`: W_ORDER, KV_BITS_GS, PRUNE): per layer, 7 weight linears × {2,3,4} bits, plus K and V each with (bits, group) ∈ {(2,32),(2,64),(2,128),(3,32),(3,64),(3,128),(4,128)} × ThinK prune ∈ {0,16,32,48,64}. That gives 36 layers × 2,679,075 options. Memory = `utils/func.compute_memory`, the search's own objective: n_token 16384, residual 128, sink 8, group 128. It is additive over 324 components. |
| `e0013_sample.py` | `frame` mode: the KA-sampler and KA-memory tests, `frame.json`, and N_b bounds. `draw` mode: n distinct draws per seed and budget. |
| `e0013_fresh_keys.py` | Reruns the unchanged E-0001 v3 inventory and dumps the fresh cluster keys of the six tasks. It asserts the prereg counts (373/792/756/753/2375/2392). |
| `e0013_prep.py` | Frozen hash split: keys are ordered by sha256('E-0013-split\|key'), the first ⌊n/3⌋ are panel-eligible, and the rest (≥ 2/3) are reserved. It rebuilds the panel items from each task's full HELMET pool. |
| `e0013_score.py` | GPU scorer. Greedy generation exactly as `utils/helmet.pred_helmet`, plus the top-20 raw logits of the first generated token, per-item score, tokens and memory bytes. It also has a `--replay` mode. |
| `e0013_analyze.py`, `e0013_figs.py` | W_b, the joint cluster bootstrap (B = 2000), Clopper–Pearson prevalence bounds, format-failure shares, ICL logit margins, and sanity tests 2 and 4. Tested on synthetic files only. |

**Sampler method (deviation in mechanics, same target distribution).** An exact byte-level DP would need about 5×10⁷ budget states × 324 components, which is infeasible. The implementation instead:
1. floors the component costs to units of 16384 bytes, which gives a superset of the feasible set;
2. counts completions by DP in float64 (the whole space is about 10²³¹, below the float64 range);
3. samples the superset uniformly, layer by layer, in proportion to completion counts;
4. rejects any draw whose exact integer byte count exceeds floor(b·2³⁰).

A uniform draw on the superset, conditioned on feasibility, is uniform on the feasible set. A ceiling-DP gives a lower bound on N_b.

## Commands (from the repository root, through the job command)
```
<job> --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash .../cpu_job.sh "python3 -u tests/rloop/e0013_sample.py frame /NAS/SJ/actquant/rloop/experiments/E-0013/results/frame"
<job> --gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60 -- bash .../cpu_job.sh "pip install -q --no-deps <hub 0.30.2> <transformers 4.51.3> && python3 -u tests/rloop/e0013_score.py --cfgs knap:7 --replay 2 --out .../results/replay_smoke"
<job> (same A100 flags) ... "python3 -u tests/rloop/e0013_score.py --cfgs knap:7,7,7 --logits_off_cfgs knap7_rep2 --tasks json_kv --replay 3 --out .../results/replay_det"
<job> --gpus 0 (cpu-max10 flags) ... "python3 -u tests/rloop/e0013_fresh_keys.py .../results/fresh"   # still running at report time
```
Environment: actquant:260518 docker image, transformers 4.51.3 wheel (as in E-0002), Qwen3-8B bf16, AWQ table `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16`, KIVI + ThinK with Hadamard KV rotation, 16K HELMET inputs. Replays ran on A100-80GB (node n78 for `replay_smoke`).

## Known-answer / sanity results
| test | result | detail (`results/frame/frame.json`, `results/replay_*/knap7*.jsonl`) |
|---|---|---|
| 1. Sampler uniformity (toy, 4 layers, 42 feasible configs, 10⁵ draws) | **pass** | Exact path: χ² p = 0.883, DP count 42 = enumeration, first-choice shares 0.452/0.357/0.190 vs observed 0.453/0.356/0.190 (max \|z\| 0.52). Rejection path (unit 4, superset 65): χ² p = 0.444. No draw outside the feasible set. |
| (extra) Byte formula = `get_net_info` memory | **pass** | 52/52 equal, including knapsack 5.155 (5,535,126,336 B ≤ 5,535,139,102 B budget) and knapsack 5.762 (6,186,885,792 B ≤ 6,186,900,389 B). |
| 2. Self-comparison zero | not run on real data | Passes on synthetic files (all differences and bootstrap differences exactly 0). |
| 3. Archived replay, token for token | **FAIL** | See below. |
| 4. Planted +2 points | not run on real data | Passes on synthetic files (D = 0.0200, inside the 95% interval). |

**Replay failure detail.** The scorer rebuilt the archived HELMET-200 items (seed 42, rows_per_task 200) and compared them with the stored knapsack 5.155 GiB run (`finals` idx 7, `m_helmet200_a100`).

| item | prompt hash | generated tokens | score (now / stored) | output text |
|---|---|---|---|---|
| json_kv #0 | match | match | 1.0 / 1.0 | differs from character 44 (after the answer UUID, inside "Key: …") |
| json_kv #1 | match | match | 1.0 / 1.0 | identical |
| json_kv #2 | match | match | 1.0 / 1.0 | differs from character 44 |
| kilt_nq #0 | match | match | 0.0 / 0.0 | identical |

Three runs in one job, two with logit capture and one without, gave token-identical outputs on all three json_kv items. So the scorer is deterministic and the logit capture does not change the tokens. The KIVI, rotation and packing source files predate the archive (last modified Nov 4–30; archive written Dec 1). The likely source is a difference between this scorer's path (`LlamaEvaluator.sample`, the same as `tests/helmet_logit_probe2.py`) and the `correlation.py --helmet` path that wrote the archive. I did not identify it.

## Population facts measured (no scoring involved)
| budget | budget bytes | log10 N_b (upper, floor-DP) | N_b lower (ceil-DP) | rejection acceptance (2000 proposals) |
|---|---|---|---|---|
| 5.155 GiB | 5,535,139,102 | 228.62 | 3.87×10²²⁸ | 0.968 |
| 5.762 GiB | 6,186,900,389 | 231.41 | 2.56×10²³¹ | 1.000 |

At 5.762 GiB the feasible set is the **entire** search space (10^231.41 = 2,679,075^36). Every legal configuration fits, so a uniform feasible draw there is a uniform draw from the whole space.

## Deviations from the prereg
1. The sampler uses floor-DP plus exact rejection instead of an exact-byte DP (same uniform target; the reason is given above).
2. The canonical map is the identity. In the evaluated fake-quant path, pruned channels are zero-filled and the head keeps 128 dims, so no two legal choices produce the same deployed tensors.
3. **Execution stopped at sanity test 3.** The smoke test, the timing pilot, the lock, the main draws, the bootstrap and s0le were not run, and no `lock.json` was written.
4. Two CPU-only jobs were first routed to L40S with one GPU each and charged 0.46 GPU-h. One replay job (`replay_smoke`, 1680 s on one A100, about 0.47 GPU-h) finished after its local wrapper hit the 2-hour shell limit, so it is missing from `jobs.jsonl`. Its log has `__RLOOP_T0/T1` timestamps.

## Results table (prereg predictions)
| metric | group | predicted | observed |
|---|---|---|---|
| panel_winners_max_over_budgets | uniform_sample | above 0.5 under C-0038 | not measured (outcome I) |
| c0046_exceedance_flag | uniform_sample | below 0.5 under C-0046 | not measured (outcome I) |

No `metrics.json` or figures were produced, because there are no scored draws.

## State left behind
- `results/frame/frame.json`: frame, component costs, N_b bounds, KA results.
- `results/replay_smoke/`, `results/replay_det/`: replay rows with gen_ids, top-20 logits and match flags.
- `results/fresh/`: the fresh-key inventory job (1701989, CPU) was still running at report time and will write `fresh_keys.json`. It is useful for a rerun.
- Panel items, draws and the lock were not created.

## What would unblock a rerun (factual)
Either of these would remove the blocking failure:
- **Find the generation-path difference.** Run `correlation.py --mode eval --helmet` on the archived knapsack row for the same items and diff its decode settings and cache path against `e0013_score.py`, then fix the scorer until 20/20 items match.
- **Amend the prereg in a new iteration.** For example, require the match only up to the scored answer, or require score and hash identity.

Measured cost so far ≈ 1.05 GPU-h. The setup cost to watch is the 26-minute HELMET-200 item rebuild per replay job.
