I've read the charter, directives, ledger and the C-0034 record; writing the S1 proposals now.

# S1 Diagnose — Thread T06 (C-0034: attention-key precision predicts retrieval loss)

## Summary
C-0034 claims that, among independent configurations at equal memory, lower key-cache (K) precision predicts larger long-context retrieval loss. Project observations already weigh against it. In the 12-02 json_kv part swap at 4.548 GiB, moving the knapsack's K bits into s0le (the J-search pick) left gold-span log-prob unchanged: −6.27 against s0le's −6.06 [OBS:context/PROJECT_recent.md]. In the 12-01 ICL (in-context learning) swaps, the K bits recovered only 6–8 % of the gap at 5.155 and 5.762 GiB [OBS:context/PROJECT_recent.md]. Those swaps involved the knapsack, so they can serve as diagnosis only. They still lower the prior probability of C-0034 [INFER]. I propose three experiments, ranked by information per GPU-hour. The top one costs 0 GPU-h: it checks whether the existing intact configurations vary enough in key bits for C-0034 to be testable at all, and then reads the slope. My confidence that C-0034 survives is low to moderate.

**Nearest previous attempts.** Three earlier attempts are close:
- G-0004 (needle, recall and key-token objectives): closed.
- Nov 30 head-granular K precision: closed. Random splits spanned 0.62 / 0.57 macro points, below resolution [OBS:context/LEDGER.md].
- LEDGER line 115: "four-bit background hid K precision."

None of the proposals below is a search metric or an objective. They are diagnostics, so the graveyard rows are not re-proposed.

---

## P1 — Archive key-bit variation audit and cross-configuration slope (0 GPU-h, CPU only)

**Targets:** C-0034, and the precondition in its notes that a null result means something only if key-bit variation is adequate.

**What is measured**
1. On the intact knapsack-independent arms that have stored verdicts (the five independent arms plus s0le, read from their `archs.csv`), compute at each budget:
   - mean K bits, mean V bits, K group size, ThinK keep ratio, mean attention-W bits and mean MLP-W bits;
   - the within-budget spread of each of these.
2. Repeat the spread calculation on the 10,520-configuration archive (`iter_200.stats`), restricted to the memory band within ±0.02 GiB of each target. This shows how much K variation the search space allows at equal memory.
3. On the arms with verdicts, regress per-item retrieval outcomes on mean K bits, with mean attention-W bits as a covariate. Retrieval outcomes are json_kv exact match and teacher-forced gold-span log-prob (from the stored logit passes); the KILT RAG tasks are a secondary readout. Use the item as the cluster and bootstrap the CI per budget.

The knapsack is excluded from every fit. It appears only as an unchanged comparator line in the per-task table.

**Predictions**

| Outcome | C-0034 true | C-0034 false (attention W carries retrieval, per the 12-02 swap) |
|---|---|---|
| K-bit spread among the arms at a target | Must be ≥ 0.5 bit for the test to be informative | Any |
| Slope of gold-span log-prob on K bits, W bits controlled | Positive at both 5.155 and 5.762, CI excluding 0 | CI covers 0, or the sign differs between the two targets |
| Partial R² of K bits vs attention-W bits | K > W | W ≥ K |

If the spread is under 0.5 bit, the result is reported as "untestable on the archive" and goes straight to P2.

**Sanity check (known answer):** the regression of json_kv log-prob on attention-W bits must recover the positive direction shown by the 12-02 causal localisation. Reading the same stored s0le logits must reproduce −6.10 at 4.548 GiB.

**Cost:** 0 GPU-h, one CPU job on cpu-max10.

**What each outcome changes in the ledger**
- Inadequate variation: C-0034 is marked untestable-by-archive, and P2 becomes the test.
- Resolved slopes with opposite signs at the two targets: C-0034 is falsified by its own `falsified_by` and goes to the graveyard.
- Positive slope at both targets that beats W: C-0034 gets supporting observational evidence, and the thread moves to P2 for a causal check.

---

## P2 — Controlled K-only degradation dose-response on intact independent configs (about 6–10 L40S GPU-h)

**Targets:** C-0034's causal content: does K precision move retrieval at all when everything else is held fixed?

**Setup**
- Use two intact independent configurations: s0le at 5.155 and 5.762 GiB. They are not knapsack-derived.
- Lower every layer's K bits by one step and then by two steps, leaving weights, V and pruning unchanged. Raise them by one step as a control.
- Memory changes, so this is a dose-response diagnostic, not a candidate.
- Read teacher-forced gold-span log-prob and top-1 on the 200 json_kv items and on one KILT task, at 16K and at 32K.
- Smoke-test on one item first.

**Predictions**

| Readout | C-0034 true | C-0034 false |
|---|---|---|
| Δ gold-span log-prob per K-bit step at 16K | Clearly below 0, roughly comparable to the 2.8 log-prob gain from the attention-W q/k swap | Within ±0.3 of 0 (in line with the −0.21 swap result) |
| Effect at 32K vs 16K | Larger at 32K (attention mass spreads over more keys) | Same or 0 |
| Raising K by one step | Gain | No change |

**Sanity check:** FP16 K (K raised all the way) must reproduce the stored s0le numbers with only the K bits changed. A deliberately extreme K setting (2-bit everywhere) must produce a large drop. This confirms that the probe can detect K damage.

**Cost:** 2 configs × 4 K levels × 2 lengths × about 15 min = about 4 GPU-h, plus 32K overhead and the smoke test, for a total under 10 GPU-h.

**What each outcome changes**
- A flat dose-response within the realistic range (±1 step): C-0034 goes to the graveyard, with a `revive_if` tied to other models or lengths.
- A steep slope that grows with length: C-0034 gains causal support, and the next stage is S2/S3 (a theory-derived K-pricing hypothesis). That would also bear on the Qwen3 32K recall losses (C-0010).

---

## P3 — Length interaction on existing 16K/32K transfer outputs (≤ 2 GPU-h)

The historical 16K→32K transfer picks recorded a Qwen3 recall drop of +4 → −32 at one budget (C-0010) [OBS:RESEARCH.md]. P3 correlates each independent arm's 16K→32K recall loss with its mean K bits, with W bits as a covariate. Only stored outputs are used; logit passes are filled in where they are missing.

| | C-0034 true | False |
|---|---|---|
| Correlation between recall loss and K bits | Negative (fewer K bits, larger loss) | ≈ 0, or tracks attention W instead |

**Sanity check:** the stored 32K recall numbers must reproduce the C-0010 figures. **Cost:** ≤ 2 GPU-h. P3 has few arms, so it is low-powered; it is worth running only if P1 shows variation.

---

## Why the top proposal beats the others
P1 costs nothing, and it decides whether C-0034 can be tested on the existing configurations at all. The claim's own notes make adequate key-bit variation a precondition. P1 can also falsify the claim outright through the cross-target sign rule. P2 is the decisive causal test and is cheap. It should run in parallel with P1, not after it: the prior swaps already suggest a near-zero K effect, so P2 is likely to settle C-0034 within one iteration. P3 is weakest because only a handful of arms provide data points.

## Parking lot
- If K proves inert, the score-channel / value-channel split (q/k ≈ 60 %, v/o ≈ 40 % of the json_kv effect) points to attention-W pricing. That belongs to another thread, not T06.