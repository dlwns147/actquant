status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0053

Feasibility check for C-0147 (quantization as accidental contextual calibration). There is no full run and no verdict.
The prereg has no predictions block, so `score.py` returns verdict "none" with the problem "no predictions block". That is
the expected result here. The five Report items are answered below.

Code hash (all of `code/`, final): `d0f1f3bd16b1659d6381cad0502ebc3b539f537e2281b2cbf8df28eb90bc20ab`. The smoke jobs ran
`labelset_smoke.py` at code_rev `bb57260a4856`, and that file has not changed since. The files added afterwards
(`class_map.py`, `overlap.py`, `smoke_analyze.py`, `make_outputs.py`) are CPU analyses of the stored and smoke outputs.

## Milestones
- [x] code written: `code/count_discordant.py`, `class_map.py`, `overlap.py`, `labelset_smoke.py`, `smoke.sh`, `smoke_analyze.py`, `make_outputs.py`
- [x] sanity test: exact match (see below; details in `results/smoke/smoke.md`)
- [x] smoke of label-set scoring: 3 arms × 12 items, rc 0; per_unit.jsonl written; score.py runs (no predictions block, by design)
- [ ] full run: none registered (feasibility)
- [x] done: all five items answered

## Sanity test (exact)
- **TREC coarse accuracy** (R17 L40S stored generations, 175 unique questions, original labels):
  - FP16 0.680 (119/175);
  - knapsack 0.789 at both 5.155 and 5.762 (138/175).
  - This equals CHARTER §6 (0.789 vs 0.680).
- **"38 vs 5"** (ICL, 5.762, knapsack-only vs s0le-only correct, A100 HELMET-200): re-derived as 38 / 5 **unique questions**. Counting rows with duplicates gives 42 / 5.
- **Inputs.** All counts come from stored outputs copied read-only from `ai_cluster_23` to `/SSD/actquant_rloop/E-0053`:
  - `search/save/rename/Qwen3-8B_{fp16,finals_7,finals_13,s0le_3,s0le_6}.jsonl` (R17, L40S, old stack);
  - `save/awq_table/<finals|s0le>/m_helmet200_a100/helmet_{7,13,3,6}_len16384/icl_*.jsonl`;
  - the FP16 A100 `m_helmet50_a100` (**50 rows per task only**; no 200-row A100 FP16 verdict exists).

## (1) Why E-0002 failed (from its exec_report.md and audit_codex.md on the login node)
- **Audit verdict.** The audit returned pass: false after 3 rounds. The only blocking item was in the reporting: equal teacher-forced label scores were used to claim identical renamed inputs. On maps 1–3 that holds only for the 63–68 score-matched questions per arm.
- **Registered gates that failed:**
  - Generated-vs-constrained parsed-class agreement was below the 95% gate for the 5.155 knapsack on maps 0–2 (0.926 / 0.909 / 0.937). Attribution of the *generated* gain was therefore not supported.
  - The GPU cap was exceeded: 3.57 GPU-h against 3.0, because of an unrecorded Slurm requeue.
- **Design deviations recorded by the audit:**
  - The "fixed" renamings were question-dependent rotations.
  - Repeat noise was measured on map 0 only.
  - There was no timed preflight.
  - The FP16 reference actually ran in bf16.
- **Result on the question.** A constant 6-class offset fitted on held-out verdict folds did not explain the gain:
  - Residual accuracy was above +0.02 in 6/8 knapsack cells (e.g. 5.155/map0: 0.120 [0.063, 0.154]).
  - The question-dependent share κ was 0.89–1.00, with every lower bound > 0.86.
  - The gold-optimal constant offset raises FP16 only to 0.731–0.749, still 0.07–0.10 below the knapsack's own optimum.
- **A structural fact found in this check** (from HELMET `data.py` `load_icl` and verified on the data):
  - Every ICL item maps classes to a **fresh random permutation of label integers**. The seed is `random.seed(local_seed)` with local_seed = sha256(question)+42.
  - The label string "2" therefore names a different class in each item. E-0002's offsets were per label **string**, so they could not represent a constant class prior, and a constant string offset is not a class prior.
  - E-0002 also fitted its offsets on verdict items, using gold-free score differences but verdict prompts.
- **How the decisive run avoids both problems:**
  - A content-free prompt per item, with the same demonstrations and label mapping, estimates each prompt's own label bias without verdict labels.
  - The class pile-up is counted in class space (`code/class_map.py` inverts each item's permutation; gold labels match R17 for 727/727 items).

## (2) Discordant counts and the class pile-up
Source: R17 map 0, unique questions, all three arms on the same stored run. "x_only" means x is correct and y is wrong.
Net = x_only − y_only.

| task | budget | knap vs FP16: knap_only / fp16_only (net) | knap vs s0le (net) | s0le vs FP16 (net) |
|---|---|---|---|---|
| trec_coarse (n=175, 6 cls) | 5.155 | 25 / 6 (+19) | 14 / 6 (+8) | 16 / 5 (+11) |
| trec_coarse | 5.762 | 21 / 2 (+19) | 20 / 1 (+19) | 8 / 8 (0) |
| trec_fine (n=152, 50) | 5.155 | 12 / 9 (+3) | 15 / 3 (+12) | 8 / 17 (−9) |
| trec_fine | 5.762 | 7 / 7 (0) | 12 / 3 (+9) | 2 / 11 (−9) |
| banking77 (n=200, 77) | 5.155 | 4 / 9 (−5) | 10 / 4 (+6) | 4 / 15 (−11) |
| banking77 | 5.762 | 3 / 2 (+1) | 4 / 1 (+3) | 2 / 4 (−2) |
| clinic150 (n=200, 151) | 5.155 | 2 / 11 (−9) | 3 / 5 (−2) | 3 / 10 (−7) |
| clinic150 | 5.762 | 3 / 2 (+1) | 4 / 0 (+4) | 2 / 5 (−3) |
| **pooled 4 tasks** | 5.155 | 43 / 35 (**+8**) | 42 / 18 (**+24**) | 31 / 47 (−16) |
| **pooled 4 tasks** | 5.762 | 34 / 13 (**+21**) | 40 / 5 (**+35**) | 14 / 28 (−14) |

**Against the gate** (≥ ~30 net discordant items):
- Knapsack vs FP16 misses it in every task and when pooled, at both budgets. The largest values are +19 (TREC coarse alone) and +21 (pooled at 5.762).
- Knapsack vs s0le passes only when pooled at 5.762 (+35; A100 rows give the same picture, 38 − 5 = +33 unique questions). It misses at 5.155 (+24) and in every single task.
- On TREC coarse the net is +19 against FP16 and +19 against s0le at 5.762, from 23 and 21 discordant items.

**Class pile-up, in class space** (TREC coarse classes 0 ABBR, 1 ENTY, 2 DESC, 3 HUM, 4 LOC, 5 NUM; `results/class_space.json`):
- **The loser's wrong class on knapsack-only items, TREC coarse:**
  - vs FP16 at 5.762: 21 items, 5 classes; ENTY 9 (0.43), LOC 6, DESC 4; top-2 share 0.71.
  - vs FP16 at 5.155: 25 items, 6 classes; ENTY 9 (0.36); top-2 0.64.
  - vs s0le at 5.762: 20 items; ENTY 7 (0.35); top-2 0.65.
- **Reference, FP16's wrong predictions on all 175 items:** ENTY 19, DESC 17, LOC 11 of 56; top-1 0.34, top-2 0.64. The discordant items pile into the same two classes (ENTY, then DESC/LOC) at about the same concentration as FP16's errors overall.
- **Prediction marginals over all 175 items** are nearly equal to the gold marginal for every arm. FP16 predicts DESC 39 / LOC 37 / ENTY 33 against gold DESC 34 / ENTY 33 / LOC 33. Each arm's top-1 share is 0.22–0.23 against 0.19 for gold.
- **TREC fine, banking77, clinic150:** the loser's wrong classes on discordant items are spread out, with the number of classes close to the number of items (e.g. banking77 knap-vs-s0le 5.155: 10 items, 10 classes). There is no pile-up into 1–2 classes.
- **Label-string space**, for comparison: FP16's wrong strings on knapsack-only TREC coarse items at 5.762 are "2" 7, "1" 4, "3" 4 of 21.

Per-item records with gold, each arm's prediction and class are in `results/outputs.jsonl` (350 rows).

## (3) Full label-set log-probs on the 16K path, all three arms (smoke, ≤ 20 items per arm)
- **What was run.** `code/labelset_smoke.py` on the tf5 stack (gs15, GPUs 0 and 1, sdpa, KIVI real cache path, bf16). Arms: FP16 (axis_impact row 0), knapsack finals:13, s0le:6. 12 items per arm (3 per task: the first 5.762 discordant items).
  - Every label in the item's label set (6 / 50 / 77 / 151) is scored as log P(" "+label tokens) + log P(newline stop).
  - Labels are 1–3 digit tokens + stop. Both the sum and the length-normalised mean are recorded; their argmax differed on 1/36 items.
  - Each item is scored once for the real prompt and once for its content-free prompt.
- **Works:** prompt hash equals the stored run on 36/36; exit code rc 0; peak memory 32.5 GiB.
- **Constrained argmax = stored generated prediction:**
  - vs R17 L40S: FP16 12/12, knapsack 11/12, s0le 9/12.
  - vs A100: knapsack 12/12, s0le 10/12, FP16 2/2.
  - Because the tf5/Blackwell and old-stack numerics differ on 1–3 of 12 items per compressed arm, the decisive run must score every arm on one stack and not mix with stored generations.
- **Cost per item** (real + content-free prompt, all labels): trec_coarse 2.6–2.9 s, trec_fine 8.1–8.3 s, banking77 11.5–11.8 s, clinic150 21.2–21.5 s. Model build takes 12 s. The time is dominated by one cache deep-copy plus a forward pass per label (~0.06 s/label); prefill takes ~1 s.
- **Known-answer contrast** (passed): adding +50 to label "0" in both the real and content-free scores moves the raw argmax "2" → "0", as expected. The renormalised calibrated scores change by 5.3e-15 (expected 0). The first version of the check failed (7.93) because it skipped renormalisation; that was a bug in the check, not in the scorer.

## (4) Content-free prompts from training-split demonstrations only
- **Yes, at the code level.** HELMET `load_icl` draws each item's demos from the **train** split only (trec / banking77 train; clinic150 train, with test = validation). The content-free prompt keeps the item's demos and label mapping and replaces the question with "N/A". It was built and scored for all 36 smoke items, with lengths 13–14K tokens.
- **What the content-free argmax prefers:**
  - Label string "0" in 31/36 (arm × item) cases, against "2" in 3, "5" in 1 and "10" in 1.
  - For banking77 and clinic150 it is "0" in 18/18.
- **Contamination found** (`results/overlap.json`, `results/class_map.jsonl` stats):
  - Some test-split texts are also train texts: TREC 10/500, banking77 6/3080, clinic150 3/3100.
  - As a result, 175/175 TREC coarse and 33/152 TREC fine verdict prompts contain at least one verdict question text among their demos.
  - Each item's own question appears in its own demos for 2 / 1 / 1 / 2 items (trec_coarse / trec_fine / banking77 / clinic150).
- **Smallest fix:** drop those ≤ 10 duplicated train texts from the calibration contexts, or exclude those items. Without the fix, a content-free prompt built from an item's demos carries verdict question texts. This is a HELMET property, not something added here.

## (5) Projected GPU-h of the decisive run
- **Cost model:** all stored unique items (175 + 152 + 200 + 200 = 727 per arm), one real and one content-free prompt per item, full label set, measured rates as in (3). That is 175×2.7 + 152×8.2 + 200×11.6 + 200×21.4 ≈ 8.3 ks ≈ **2.3 GPU-h per arm**.

| scope | arms | GPU-h |
|---|---|---|
| 5.762 only | FP16 + knapsack + s0le | ≈ 6.9 |
| both budgets | FP16 + 4 compressed | ≈ 11.5 |
| both budgets, 3 content-free strings (N/A, empty, [MASK]) | FP16 + 4 compressed | ≈ 23 (×2) |
| TREC coarse + fine only | all 5 arms | ≈ 2.4 |

- **Within caps:** all scopes are under the 64 GPU-h per-experiment cap. Batching the labels against one shared prefix would remove most of the per-label cost; that path is untested.
- **This check used** 0.25 GPU-h (smoke jobs 308 s + 613 s) and CPU for the counts.

## Breakdown and outputs
- **Breakdown:** by task × budget × arm pair in (2); by predicted class in `results/class_space.json` and `results/discordant.json`. `per_unit.jsonl` (`results/`, counts) and `results/smoke/per_unit.jsonl` carry `by` = task / budget / arm / predicted class.
- **Smoke examples** (`results/smoke/outputs.jsonl`, `lp_*.jsonl`):
  - **TREC coarse i=45, gold "4".**
    - FP16 picks "2": lp −0.477 against gold −2.352, gold rank 3, top-2 margin 1.00. Its content-free scores favour "0" (−1.07), with "2" at −2.07 and "4" at −2.07. Calibrated: still "2".
    - Knapsack picks "4" (lp −0.493, margin 1.375), so the knapsack wins this item. Its content-free scores also favour "0" (−0.95), with "4" at −2.95.
    - s0le picks "2" (margin 0.75). The stored R17 prediction for s0le was "1", the A100 prediction "2".
  - **TREC fine i=29, gold "20".**
    - FP16's raw pick is "46" (margin 0.19, gold rank 4); calibration flips it to "20", which is correct.
    - s0le's raw pick is "33" (gold rank 5); calibration gives "20".
    - The knapsack picks "20" both raw and calibrated.
  - **Banking77 i=35, gold "5"** (a loss for every arm): all arms pick "69"; the knapsack has the gold at rank 2 (−1.94 against −0.40). The stored R17 knapsack prediction was "5", while A100 and tf5 give "69".
- **Failure types in the stored outputs:**
  - All discordant ICL outputs are valid label strings. Generated length is 3 tokens on TREC coarse, 3–5 elsewhere; knapsack and s0le have the same length distribution.
  - Errors are wrong-but-valid labels, not format failures (generated text is not stored beyond the parsed label and token count).

## Deviations from the prereg
- **Sanity "38 vs 5":** it matches as unique questions (A100 rows: 42 / 5).
- **FP16 source:** the stored A100 FP16 has only 50 rows per task. All FP16-involving counts therefore use the R17 L40S generations (old stack, 175/152/200/200 unique questions); the knapsack-vs-s0le counts are given on both sources.
- **Smoke items:** the 12 items per arm were chosen as discordant 5.762 items, not at random. Smoke accuracies are not representative.
- **Extra input:** the TREC HF dataset (`hf_offline/CogComp__trec`, 117 MB) was copied from the login node to `/SSD/actquant_rloop/E-0053/HELMET/hf_offline`. The other HELMET files are symlinks to E-0038's copy.

## Problems / what a fix round needs
- The decisive prereg must:
  - (a) rescore all arms on one stack;
  - (b) remove the ≤ 10 duplicated train texts from calibration contexts, or exclude the affected items;
  - (c) count classes through each item's permutation;
  - (d) note that only the pooled knapsack-vs-s0le contrast at 5.762 reaches ~30 net. Knapsack vs FP16 reaches +21 pooled and +19 on TREC coarse.

## Calls
- 2026-12-08 · exec_1:
  - **What it did:** re-derived the sanity counts; counted discordant items and the class-space pile-up; ran the label-set and content-free smoke (3 arms × 12 items, GPUs 0/1); projected cost.
  - **Files written:** experiments/E-0053/{report.md, jobs.jsonl, code/*, results/*}.
  - **Written outside the repo:** /SSD/actquant_rloop/E-0053/ (copied stored outputs, archs, HELMET symlinks + TREC data).
  - **No project code changed.**

## Cleanup
- **Deleted:** nothing; no temp files were created outside the listed folders, and no `__pycache__` was written in E-0053.
- **Left on purpose:**
  - `/SSD/actquant_rloop/E-0053/{rename,a100,archs}` (3.8 MB): the inputs of every count in this report.
  - `/SSD/actquant_rloop/E-0053/HELMET` (117 MB TREC data + symlinks to E-0038's HELMET): needed to re-run `class_map.py` and `labelset_smoke.py` and by the decisive run. If E-0038's HELMET copy is removed, the symlinks break.
- **Running processes:** none (both smoke jobs exited rc 0).
