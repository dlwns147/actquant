# S3: Competing hypotheses for C-0014, C-0022 and C-0023 (iteration 3, main thread)

**Summary.** The focus claims ask why no procedure that is independent of the knapsack has beaten it at 5.155 and 5.762 GiB, and whether a prospective verdict could even detect such a win. I propose six hypotheses with different causal mechanisms. Two are "boring":
- the archived win is inflated by verdict construction and variance;
- the win depends on which AWQ calibration draw was used.

Four are substantive: a generator-reach failure, a decision-event metric mismatch, a search-method convergence failure, and a long-context K-cache mechanism. The E-0001 facts the PI released (not yet formally audited) already settle one thing: the §7 verdict as written cannot be run prospectively. All 8 LongBench-16K tasks, msmarco rerank and TREC coarse/fine have zero fresh clusters. Any test therefore has to use json_kv, the three KILT tasks, banking77 and clinic150. My confidence in how the hypotheses are ranked is moderate. The ranking rests on reasoning from archived observations; none of it has been tested by an audited experiment.

## 0. Target and what is already known

**Targets.**
- **C-0014** (question): what effect size can the prospective joint verdict resolve against both baselines?
- **C-0022** (fresh-item scarcity): a required task has zero eligible fresh items.
- **C-0023** (variance): the margin needed for 80% joint power, δ80, exceeds 1.3 macro points.

**C-0022 is effectively confirmed by the PI's E-0001 summary.** The 12 tasks listed above have 0 fresh clusters. Fresh cluster counts are 373 for json_kv, 792 / 756 / 753 for KILT NQ / TriviaQA / HotpotQA, 2375 for banking77 and 2392 for clinic150. [OBS:process/directives.md] [OBS:experiment/exec_report.md]
- Consequence: CHARTER §7 needs fresh verdict items, an 8-family macro and simultaneous positive lower bounds. That combination is **infeasible as written**. [INFER] This is a blocking PI decision because it changes the success test. I raise it here rather than work around it.

**C-0023 is unresolved.** The only evidence is an exploratory HELMET-50-residual simulation, which gave δ80 ≈ 1.7 macro points. [OBS:process/directives.md]

**The phenomenon to explain.** On the enlarged verdict, knapsack minus s0le is +0.87 [+0.11, +1.60] at 5.155 and +1.06 [+0.38, +1.75] at 5.762 macro points. The verdict was scored once per arm with paired 95% CIs. [OBS:knowledge/claims.jsonl C-0001] Two more facts constrain the explanations:
- Even a benchmark oracle over the five knapsack-independent arms trails the knapsack by 1.01 / 0.92 macro points (C-0003). [OBS:knowledge/claims.jsonl C-0003]
- Every verdict-scored pool was J-selected or J-family-selected (C-0004). [OBS:knowledge/claims.jsonl C-0004]

## 1. Hypotheses

### H1 (boring): evaluation construction and variance inflate the archived gap
1. **Mechanism.** Three properties of the verdict can inflate the gap:
   - duplicated prompts are counted as independent items (TREC has 200 rows but only 175 / 152 unique hashes);
   - a few task families carry the gap (TREC coarse +9.7 at 5.762 was the only HELMET task surviving Holm correction);
   - item-level CIs ignore prompt-cluster dependence.

   If so, the "win" is mostly a few clustered tasks, and a prospective test restricted to fresh tasks would see a much smaller true gap.
2. **Unique prediction.** Re-score the existing verdicts with cluster-level resampling (deduplicated prompts) and restrict to the six tasks that still have fresh items. The knapsack−s0le gap at 5.155 then has a 95% CI that includes 0, and its point estimate is below 0.5 macro points. No other hypothesis predicts that the gap shrinks under re-scoring alone.
3. **Falsified by.** A cluster-resampled, fresh-task-restricted lower bound above 0 at both targets.
4. **Evidence.**
   - For: duplicate TREC hashes [OBS:knowledge/graveyard.jsonl G-0140]; only trec_fine survived taskwise Holm at 5.155 [OBS:knowledge/graveyard.jsonl G-0141]; a pooled SE of 0.183 versus target-specific SEs of about 0.35–0.38 [OBS:prev/synthesis.md].
   - Against: the 5.762 interval is well clear of 0 [OBS:C-0001].
5. **Prior: medium.** At 5.155 the lower bound is only +0.11, so modest clustering could erase it. At 5.762 erasure is less likely.
6. **If true.** The search target becomes "win on the tasks that can be measured prospectively", which changes what any metric has to explain.

### H2 (boring): the knapsack's win depends on the AWQ calibration draw (C-0015)
1. **Mechanism.** AWQ scales come from one calibration draw. Allocations that differ by about 1 macro point may differ by less than the verdict changes between draws, so the observed sign is partly a realization of one draw.
2. **Unique prediction.** Re-quantize the knapsack and s0le target allocations with 3 independent AWQ calibration draws each, at 5.155 and 5.762. The SD across draws of the paired difference is ≥ 0.7 macro points, and at least one draw reverses the sign at one target.
3. **Falsified by.** An SD across draws below 0.3 macro points with the same sign at both targets on all draws.
4. **Evidence.**
   - For: the calibration-data effect is reported in a verified paper [FACT:arXiv:2311.09755].
   - Against: another verified paper reports that the effect has diminished for modern LLMs [FACT:arXiv:2405.20835].
   - Neither paper tests allocation contrasts. Re-measurement reproduced the gold log-probs (−6.06 vs −6.10), but that was the same draw [OBS:CHARTER.md §4].
5. **Prior: low–medium.** The papers point in both directions, and allocation-level draw sensitivity has never been measured here.
6. **If true.** Draw robustness becomes part of the selection objective. Every PoC would also need draw replicates.

### H3: generator reach. J-driven search never visited the winning region (C-0011)
1. **Mechanism.** Every independent pool was produced by optimizing J. J measures prose fidelity on 16 gov_report documents. It concentrates bits in components that dominate prose divergence and starves the components that set task decisions. So the oracle over these pools loses (C-0003) because the generator never proposed a better config, not because the selector failed.
2. **Unique prediction.** Draw a metric-free uniform sample of feasible configs at 5.155 and 5.762 and score it on fresh items. Its best-of-N matches or beats the knapsack on the fresh-task macro. Within that sample, J rank correlates with fresh-task score at ≤ 0.1 (Spearman).
3. **Falsified by.** A uniform sample of adequate size (say N ≥ 32 per target) whose best config is significantly below the knapsack. That also triggers CHARTER §8's search-space pivot, provided no supported mechanism explains the knapsack's win.
4. **Evidence.**
   - For: C-0004 (pools are J-selected only); C-0002 (J ranks the knapsack below s0le at both targets).
   - Against: the R15 archive witness test forecast a prevalence of about 1% [OBS:context/LEDGER.md line 108]. That forecast was never run.
5. **Prior: medium.** This is the one route the record has not closed.
6. **If true.** The space opens to search methods whose proposal distribution is not shaped by J, such as space-filling or decision-aware generators.

### H4: decision-event mismatch. Damage acts through rare discrete output events that averaged fidelity cannot see
1. **Mechanism.** Verdict scores change through discrete events, while token-averaged divergence is dominated by frequent low-stakes tokens. The events are:
   - suffix copy errors in json_kv;
   - abstention ("unanswerable") in qasper;
   - answer identity in ICL, where first-token top-1 is 1.000 for both arms yet 38 vs 5 items are uniquely correct.

   The probability of these events depends on the margin at a few decision positions. The knapsack's per-layer FP16 sensitivities happen to protect those margins better. [INFER]
2. **Unique prediction.** Build a benchmark-free probe that counts decision events (copy, abstain, identity flips) on synthetic, non-verdict long-context inputs. It ranks the intact arms at 5.155 and 5.762 in the same order as the verdict. The same arms rank in the opposite order under J and TR (C-0002).
3. **Falsified by.** The probe ranks the knapsack at or below s0le at both targets, or its ranking agrees with J's.
4. **Evidence.**
   - For: C-0005 (identity, not first token); C-0006 (gold-span log-prob AUROC .952 vs first-token margin .675 for json_kv); C-0007 / C-0013 (same-class decision errors).
   - Against: about 30 non-J readings already failed (C-0002), including margin erosion and branch intervention [OBS:CHARTER.md §6].
   - Nearest previous attempt: "margin erosion" and "branch-intervention D". H4 differs because it scores event counts on free-running generation, not margins at fixed positions. Under the graveyard rule this difference still has to be argued as a new mechanism.
5. **Prior: medium–low.** The observations fit, but neighbouring readings failed.
6. **If true.** It opens benchmark-free search metrics defined on output events rather than on distributional fidelity.
7. **Risk.** A synthetic copy probe is close to json_kv. Keeping it benchmark-free requires that the probe is built without any verdict items.

### H5: search-method non-convergence. s0le is a noisy draw from a broad set of configs with near-equal J
1. **Mechanism.**
   - The stage-2 search improved no incumbent in 162 of 200 batches, and the target picks arrived late, in rounds 149–174 (C-0009).
   - Near the optimum, J differences fall below noise, while allocations still move far (C-0018).
   - As a result, the target pick is effectively random within a J-equivalent set whose verdict spread is wide.
   - This failure lies in search and tie-resolution, not in the metric's direction.
2. **Unique prediction.** Re-run stage 2 with 3 new seeds under the same 50×200 budget. The target-budget picks:
   - fall within the J noise band of s0le;
   - differ from it by more than 0.3 in-band allocation SDs;
   - show a fresh-item verdict spread of at least 1 macro point between seeds.
3. **Falsified by.** Reseeded picks that converge in allocation, or whose verdict spread stays below 0.4.
4. **Evidence.**
   - For: C-0009 and the parked question C-0018.
   - Against: C-0003. The oracle over five differently-scored arms still loses, which suggests a spread of about 1 point does not reach the knapsack.
5. **Prior: low–medium.**
6. **If true.** It opens search methods with explicit noise-aware acceptance or a characterization of the near-optimal set.

### H6: long-context K-cache precision drives retrieval-type tasks that J does not see
1. **Mechanism.** At 16K, retrieval and copy depend on key precision in the attention scores. A 16K prose-summary corpus is insensitive to K-cache error, so J-selected arms trade K bits for weight bits. [SPEC]
2. **Unique prediction.** Across the knapsack-independent arms with verdicts only (no knapsack configs used), the mean K-cache bits per layer predict json_kv and KILT scores at fixed budget better than mean weight bits do, with a sign consistent across both targets. Separately, the Qwen3 32K recall loss (C-0010) grows faster for arms with fewer K bits.
3. **Falsified by.** Within-budget K-bit slopes near 0, or slopes of opposite sign across targets.
4. **Evidence.**
   - For: C-0010 (recall losses grow with length for Qwen3); a verified paper on quantization and long-context tasks [FACT:arXiv:2505.20276].
   - Against: the RoPE attention-logit error metric was closed [OBS:context/LEDGER.md line 97]. This is a different, allocation-level variable, not that metric.
5. **Prior: low.** The few independent arms give little allocation spread.
6. **If true.** It opens context-length-aware metrics that weight KV error by retrieval exposure.

## 2. Discrimination table

The candidate measurements:
- **M1:** cluster-resampled, fresh-task-restricted re-score of the archived verdicts (CPU, 0 GPU-h).
- **M2:** AWQ draw cross: 2 arms × 2 targets × 3 draws on the 6 fresh tasks.
- **M3:** a uniform feasible sample (N ≈ 32 per target) scored on fresh items.
- **M4:** 3 reseeded J stage-2 runs, with their picks scored on fresh items.
- **M5:** K-bit regression on existing independent arms (CPU, 0 GPU-h).
- **M6:** synthetic decision-event probe on the intact arms (L40S).

| Hypothesis | M1 re-score | M2 draw cross | M3 uniform sample | M4 reseed J | M5 K-bit regression | M6 event probe |
|---|---|---|---|---|---|---|
| H1 artifact / variance | gap CI includes 0 at 5.155 | not diagnostic | knapsack is not special; many samples tie it | not diagnostic | not diagnostic | not diagnostic |
| H2 calibration draw | unchanged | SD ≥ 0.7, sign flips | high spread on replicates | not diagnostic | not diagnostic | ranking unstable across draws |
| H3 generator reach | unchanged | small SD | best-of-N ≥ knapsack; J vs score ρ ≤ 0.1 | picks stay inside the J region and lose | weak | not diagnostic |
| H4 decision events | unchanged | small SD | event-probe score tracks fresh score inside the sample | spread unrelated to J | weak | knapsack > s0le at both targets, against J |
| H5 non-convergence | unchanged | small SD | not diagnostic | spread ≥ 1 point at equal J | not diagnostic | not diagnostic |
| H6 K-cache | unchanged | small SD | K bits predict fresh score inside the sample | not diagnostic | K slope > 0 at both targets | copy and retrieval events track K bits |

**Highest discrimination per GPU-hour.**
- **M1 and M5 cost 0 GPU-h and should run immediately in parallel.** M1 alone confirms or kills H1, and it also changes the effect size every other PoC is powered against.
- **Among GPU measurements, M3 restricted to the 6 fresh tasks is the most discriminating.** It is the only measurement with distinct predictions for H1, H3, H4 and H6 at once. It also answers the never-tested feasibility question C-0011 and the §8 kill criterion. Its cost is N configs × 2 targets × a 6-task fresh-item verdict.
- **I don't know the per-run cost of a fresh-task verdict on an A100.** The cheapest check is to read the wall time of an existing `m_helmet200_a100` job log. If 64 configs exceed the 64 GPU-h cap, drop N to fit, or run M2 first as a gate (12 runs). H2 being true would make every other GPU comparison uninterpretable without replicates.

## 3. Items for the PI and the decision
- **Blocking: CHARTER §7 cannot be met as written.** LongBench-16K, msmarco and TREC have zero fresh clusters. The success test needs to be redefined, for example as a fresh-task macro over json_kv, the three KILT tasks, banking77 and clinic150, possibly with new long-context items generated for json_kv. This is a PI decision.
- **Suggested threads (one per independent gap):**
  - a verdict thread: M1 plus the M2 gate;
  - a generator thread: H3 with M3;
  - a metric thread: H4 with M6, with a smoke test on one item first;
  - a search-method thread: H5 with M4.
  - H6 rides on M5 and M3 at no extra cost.

## Parking lot
- The Llama-3.1-8B and 32K–128K transfer question (C-0017) stays parked. It is out of focus for this iteration.