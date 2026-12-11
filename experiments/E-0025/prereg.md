# Preregistration — Do task-specific allocation gains transfer?

Select a common allocation and a separate allocation per task on half the questions. Compare the locked choices on the other half to see whether task-specific gains persist. Use the scheduled uniform trial's stored outputs, with intact knapsack as a reference for absolute competitiveness.

- Type: discriminative
- Target claims: C-0096 (task-specific allocation gains transfer), under C-0094 (what limits fixed-cost joint compression search).
- Code change: new
- Depends on: E-0022 (band-uniform allocation trial). Require the audited complete first panel regardless of the upstream prevalence verdict.
- Size: One frozen pool of 20 draws per cap, one greedy run per allocation, six tasks and 100 paired clusters per task. Use 50 clusters per task to select and 50 to judge. The archived grid-versus-knapsack paired standard deviations range from 0 to 30.13 percentage points per cluster. At 50 clusters per task, the archived variance implies approximately 1.08 points of standard error for a six-task contrast at 5.762 GiB and 1.50 points at 5.155 GiB. The primary threshold is two points. With a 1.08-point standard error the approximate 95% half-width is 2.1 points, so a held-out gap above roughly 4.1 points or below roughly −0.1 points could decide. Use observed contrast variance for the actual decision. [OBS:experiment/results/per_task_sd.csv] [OBS:experiment/results/sizing.json] [INFER]
- Inputs: Under `/login2-data/leesangjun/SJ/actquant/rloop/experiments`, verified `E-0022/results/draws/draws_band_5.155.json`, `E-0022/results/draws/draws_band_5.762.json`, `E-0023/code/analyze.py` as a scoring reference, and `E-0023/results/runs/grid344/grid344.jsonl` and `E-0023/results/runs/knap7/knap7.jsonl` as smoke inputs. The dependency must supply its passing audit, `E-0022/results/panel/panel_items.jsonl`, and the `E-0022/results/p1` score files for all 40 manifest draws and `knap7` and `knap13`. The first-panel directory and manifest were absent at registration. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/draws]
- Start from: none. Implement a standalone CPU reader in `tests/rloop/task_tradeoff_split.py`, following the verified paired scoring convention in `E-0023/code/analyze.py`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/task_tradeoff_split.py --selftest --smoke-pair /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/grid344/grid344.jsonl /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/knap7/knap7.jsonl --task json_kv --limit 1"`
- Expected fields: `fixture_pass`, `task`, `cluster`, `input_sha256`, both configuration names, original scores, paired difference in percentage points, generated-token counts and first-step top token IDs.
- Question: At 5.762 GiB, does selecting a separate allocation per task yield a held-out six-task advantage of at least two percentage points over selecting a common allocation from the same pool?

## Machine-readable predictions

```predictions
- claim: C-0096
  role: win
  metric: win_flag
  group: heldout_5.762
  direction: above
  threshold: 0.5
  why: "The valid primary lower bound reaches two percentage points over the locked common-allocation rival."
- claim: C-0096
  role: kill
  metric: kill_flag
  group: heldout_5.762
  direction: above
  threshold: 0.5
  why: "The valid primary upper bound falls below two percentage points over the locked common-allocation rival."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted outcome | Discriminator |
|---|---|---|
| C-0096 (task-specific allocation gains transfer) | The held-out gap is practically positive at 5.762 GiB. | The primary lower bound reaches two percentage points. |
| Apparent specialization arises from noisy ranking or offers little practical advantage | The held-out gap is small or reverses. | The primary upper bound falls below two percentage points. |
| The available choices lack competitive quality | Either choice can score below knapsack irrespective of the gap. | Report separate absolute contrasts with knapsack and use the upstream prevalence result for coverage. |

## Design

- Manipulated variable: Selection of one intact allocation per task or one intact allocation for all six tasks.
- Controlled variables: Use identical frozen draws, hard caps, questions, prompts, scorers, hardware class, greedy decoding and equal task weights. Use only the complete first panel.
- Strongest simple baseline: Select the best six-task common allocation from all 20 draws on the selection half, then score it on exactly the same held-out clusters as the task-specific choices. Use intact knapsack only as a measured comparator.
- Model and data: Qwen3-8B at 16,384 tokens. Use `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `icl_banking77`, and `icl_clinic150` at 5.155 and 5.762 GiB.
- Seeds and units: Preserve the upstream scorer seed. Sort canonical task/cluster keys by SHA-256 of a fixed `T13-73` salt and the key, assign the first 50 per task to selection and the remaining 50 to evaluation, and use identical assignments across arms and caps. Break score ties by frozen manifest order. Verify disjoint clusters across tasks before using task-stratified variance. One frozen pool and one greedy run per allocation give no estimate of between-pool or between-run variation.
- Known-answer and sanity tests: Build an in-memory fixture with the same score structure on both halves, with two tasks and two draws scoring paired advantages `(6,−2)` and `(−2,6)` points. Recover \(F=2\), \(T=6\), and \(G=4\). Test identical draws for a zero gap and a reversal confined to the held-out half for a negative gap. Exercise win, kill and hold with independent interval fixtures. Reject missing rows, duplicate keys, inconsistent prompt or gold hashes, unexpected arm identities, mismatched scoring and over-cap draws. The real smoke pair tests alignment only.

## Metrics and statistical criterion

Primary: the equally weighted mean of the six held-out, paired task-specific-minus-common differences in percentage points at 5.762 GiB. With selections fixed, estimate variance as \(\sum_t s_t^2/(36n_t)\), where \(s_t^2\) is the paired cluster-level variance and \(n_t=50\). Use an approximate two-sided 95% Welch–Satterthwaite interval. An invalid or zero total estimated variance yields HOLD for the primary contrast, with the observed estimate still reported when valid. Record observed standard errors and group identities. [INFER]

Secondary: report the same gap at 5.155 GiB and the separate task-specific and common contrasts versus intact knapsack at both caps, with labelled pointwise intervals. Report all draws' per-task and per-cap scores, selected identities and ties, plus the selection-half gap for comparison. Retain generated token IDs, official parsed scores and first-step top-token IDs and logits for discordant outputs. Report the failure counts and denominators needed to distinguish partial copies and wrong valid labels. Invalidate an affected comparison when alignment or decoding checks fail. Mark the eight other caps unmeasured. [INFER]

## Decision rule

| Outcome | Interpretation | Claim status after audit | Next stage |
|---|---|---|---|
| Primary lower bound is at least +2 points | Task-specific choices transfer a practical advantage over the common rule at 5.762 GiB. | Support C-0096 for the locked choices. | P. If the task-specific choice also has a positive knapsack lower bound and the common choice does not, prioritize a proposal-generation method. |
| Primary upper bound is below +2 points | The locked choices fail the practical transfer prediction. | Refute C-0096 for the locked choices. | P. Prioritize a benchmark-free selector if a common choice has demonstrated headroom; otherwise use upstream prevalence to prioritize coverage. |
| Interval includes the threshold, or the required audit or alignment fails | Practical transfer remains unresolved. | Retain hypothesized status and set both flags to zero. | A for interpretation; D if a specific recoverable defect blocked the comparison. |

A positive pointwise lower bound for common-minus-knapsack provides evidence of sampled headroom at its cap. A low task-specific estimate does not rule out stronger choices in the same pool. Evidence from one cap does not establish a result at the other cap. [INFER]

## Budget

- Max GPU-hours: 0 additional.
- Max wall-clock: 2 CPU-hours after the upstream audit and complete first panel are available.

## Pseudocode

```text
verify upstream audit, manifest identities, byte caps and first-panel completeness
run synthetic fixtures and the archived one-item alignment check
join all first-panel rows by task, cluster and prompt hash
partition clusters by the fixed salted hash before reading their scores
select common and task-specific draws using only the selection half
calculate paired contrasts and intervals on the held-out half
write primary flags, per-task results and token/logit references
```
