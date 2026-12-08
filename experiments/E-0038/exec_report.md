# E-0038 exec report (interim: full run in progress)

E-0038 asks whether ranking count-preserving weight+cache swap moves by a *measured* producer→consumer dependency (C-0134) gives a better locked pick than the same moves ranked by scores permuted within depth/role strata. This covers Qwen3-8B at 16,384 tokens under the 5.762 GiB cap, and success is judged on fresh six-task accuracy. The one-item smoke ran and passed every check. The full chain (menu, fresh panel, edge tracing, objective, lock, verdict, bounds) is running detached through the job command.

## What was implemented
- New runner `SJ/actquant/search/tests/rloop/t13_dependency_poc.py` (copy in `code/`). It has these phases: `--smoke`, `menu`, `panel`, `lockpanel`, `trace`, `rank`, `objective`, `lock` and `analyze`. Verdict scoring reuses `tests/rloop/e0013_score2.py` unchanged. Bytes come from `e0013_frame.py`, and the panel follows `e0013_prep.py` / `e0013b_build.py`.
- Driver: `code/driver.sh` (log: `results/logs/driver.log`).
- Incumbent: s0le `archs.csv` row 6, 5.762 GiB, 6,182,513,760 bytes, cap 6,186,900,389 bytes (`results/smoke/smoke.json`).
- Moves: each move swaps a source-role weight between layers s and s2, so that s gets the higher bits. It also swaps a K or V cache setting between layers t and t2, so that t gets the larger-byte setting, with s < t. The move's edge is (source role, s) → (K/V projection, t). The menu has 1,914 edges.
- Edge score: the mean |change in the top-two logit margin| over the 512 scored tokens of graph window 0. The margin change comes from restoring the source's full-precision residual contribution only at the input of the receiver's k_proj/v_proj. The full-precision weight is the AWQ-scaled, unquantized weight, and the token pair is fixed before patching.

## Smoke (one real item), `results/smoke/smoke.json`
| check | result |
|---|---|
| plant test: two-path toy, measured vs injected margin change | max error 7.8e-16; ranking of big vs small plant correct |
| repeat-forward noise (graph window) | 0.0 (deterministic) |
| identity patch | margin change exactly 0.0 |
| bytes / role counts of a matched move pair (edges 1514, 1626, same stratum) | equal / equal, edit distance 4 |
| cross-split conversation overlap (fit window vs 16 eval windows) | 0 |
| intervention scores of the matched pair | 0.228 and 0.212 logits (o_proj edge: 0.225) |
| complete-window objective (incumbent, eval window 1) | token-mean JSD 0.00596 over 512 tokens |
| time | 2.4 s per edge, 2.2 s per scored forward, 2.5 s per build; peak 19.7 GiB on L40S |
| projected GPU-h | about 3.6 (cap 12) |

## Deviations so far
- Source roles are o_proj, gate_proj, up_proj and down_proj only. q/k/v sources are not traced, because their contribution passes through the KIVI attention, which cannot be re-run without side effects on the cache. Both arms use the same menu.
- Each arm picks its top 8 *edges* with distinct endpoints. For each edge, the endpoint used is the partner pair with the smallest canonical arch hash.
- (Earlier note withdrawn: the smoke job does have its `jobs.jsonl` row, 20261204-165428_e1b55a_cpu_job, 0.276 GPU-h.)

## Progress (18:39, 12-04)
- Step 1 is done. The menu, the 16 evaluation windows and the fresh panel were built in 7 CPU jobs plus `lockpanel` (`results/menu/`, `results/panel/`).
- Step 2 is done. All 1,914 of 1,914 edges were traced in 8 L40S shards of 0.265 GPU-h each (`results/trace/`).
- Step 3 is running: rank, then the objective for every distinct endpoint, then lock. The rank log lists both arms' top-8 *score values* as identical (0.2872 … 0.2561). Whether the matched arm picked different *edges* will be checked in `results/rank/rank.json` (`shared_edges_between_arms`).

Final results will be appended when the chain finishes.
