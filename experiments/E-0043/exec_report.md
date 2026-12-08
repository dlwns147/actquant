# E-0043 (E-B: equal-memory disagreement between the independent-head and joint-head value screens) — exec report

E-0043 asked whether, at equal memory, the config preferred by a joint-head value screen answers fresh lookup prompts better than the config preferred by an independent-head screen. Both screens were computed and frozen as planned. The run then stopped at the preregistered known-answer test. That test needs 8-bit value cache in the answer-reading layers to beat 2-bit by at least 0.20 exact match; the observed gap was 0.02 (0.92 vs 0.90 on 100 calibration items). The pipeline applied the bits correctly, so the test's premise does not hold on this task. No judge items were scored, so `metrics.json` was not written, and the run is reported as **infeasible as registered**.

## Question
At equal memory, does the member that the joint screen prefers answer fresh synthetic key-to-value lookup prompts better than the member the independent-head screen prefers? Model: Qwen3-8B, prompts of about 16K tokens.

## What ran
All GPU work ran through the job command on A100-80GB as Slurm job 1719885 (rc 0, 1.29 GPU-h measured in `results/jobs.jsonl`). The steps ran in this order:

1. **One-item checks**, judge item 0:
   - Archive pool config 0: exact match 1, margin 6.0, 36 generated tokens (`results/smoke/pool0.jsonl`).
   - FP16 model plus the aligned injected error: exact match 1, margin 7.125, injected in all 36 layers (`results/smoke/fp16_aligned.jsonl`).
   - Every field the prereg expects was produced: exact_match, gold_minus_rival_logit_margin, split, memory_bytes. S_indep and S_joint are in `stage1/pool_scores.jsonl`.
2. **Screens** (`search/tests/rloop/e0043_screen.py`):
   - Model and text: FP16 Qwen3-8B on wikitext-2-raw-v1 train, two independent draws of 16 disjoint 16,384-token windows (seed 43, `stage1/calib_docs.json`).
   - Quantities: for each of the 36 layers and 35 legal value options, S_indep = Σ_g Σ_h‖W_O^h A_h dV‖² and S_joint = Σ_g‖Σ_h W_O^h A_h dV‖² (`stage1/tables.npz`).
   - dV is the deployed value fake-quant error: ThinK V mask, Hadamard rotation, sink 8, residual 128. A_h is the FP16 attention of the last 512 positions.
   - Screen self-checks passed (`stage1/pairs.json`): error falls monotonically with bits in every layer and draw, and 0 ≤ S_joint ≤ 4·S_indep everywhere.
3. **Verification gate:**
   - Data: 20 calibration lookup items in FP16 (`stage1/gate.json`).
   - Rule: a layer counts as read if its attention mass on the gold record is at least 10× the uniform share.
   - Result: 9 layers are read (13, 19–24, 28, 29). Layer 24 carries the most mass, 0.195–0.303 per item, against a uniform share of about 0.004.
4. **Pairs**, frozen before any judge item (`stage1/pairs.json`, `stage1/pair_candidates.json`):
   - Pool: 200 configs per cap.
   - Candidates: pairs byte-matched within 0.1 % where the two screens keep opposite calls on both draws. There are 5 at 5.155 GiB and 3 at 5.762 GiB.
   - At 5.155 GiB, none of the 5 candidates differs in value settings on a read layer, so no pair is eligible there.
   - At 5.762 GiB, the frozen pair is pool 256 (joint choice) vs pool 225 (independent choice). They differ in value settings on layers 0, 2, 7, 29, 33 and 34; layer 29 is a read layer. Memory: 6,175,818,272 vs 6,180,931,648 bytes.
5. **Known-answer pair**:
   - Configs: the highest-memory 5.155 pool config, with value bits in the 9 read layers set to 2 (group 128) or 8. No value pruning in those layers.
   - Items: 100 calibration items, j = 100..199.
   - Rows: `results/rows/sanity_v2.jsonl` and `results/rows/sanity_v8.jsonl`. Summary: `results/sanity_summary.json` (written by `code/sanity_check.py`).

Commands: `code/run.sh stage1` (exact command strings are in `results/jobs/*.sbatch`); `python3 code/sanity_check.py`.

## Known-answer result (`results/sanity_summary.json`; 100 items, one decoding run per arm)
| Quantity | 2-bit V in read layers | 8-bit V in read layers | Required |
|---|---|---|---|
| Exact match | 0.90 | 0.92 | 8-bit ≥ 2-bit + 0.20 (tolerance 0.05) |
| Difference, with 95 % item bootstrap CI | — | +0.02 [−0.02, 0.06] | ≥ 0.15 |
| Items only one arm answers correctly | 1 (2-bit only) | 3 (8-bit only) | — |
| Mean gold-minus-rival logit margin | 3.589 | 3.859 | — |
| Relative value error on the gold rows, read layers | 0.248 | 7.8e-5 | — |
| Relative value error on the gold rows, other layers (same in both arms) | 0.265 | 0.265 | — |

The bit setting reaches the cache: the gold-row value error differs by more than 3,000×. The 8-bit arm's margin is higher on 59 % of items, by 0.27 on average. Exact match on this lookup task barely responds, even though the base config already runs 2-bit value cache in most of the other layers. So the judge cannot show value-precision effects of the size the prereg's 0.05 win margin requires. Under rule 3 the real experiment was not run.

## Why this is infeasible as written, and what would fix it
1. **Known-answer test.** Value precision does not move exact match on 16K UUID lookup by anything near 0.20. A fix needs a judge whose exact match responds to value error. Two options: confirm sensitivity on a pilot before preregistering a threshold (for example, all-layer 2-bit vs 8-bit value cache), or a lookup that needs more value content per answer. Alternatively, make the gold-vs-rival logit margin the primary readout; it does respond (+0.27 mean).
2. **Second pair.** No eligible pair exists at 5.155 GiB: all 5 disagreeing candidates differ only in layers the gold record is not read from. The "both pairs" win rows therefore cannot be met as written. Under the prereg's decision table, that cap falls in the "no eligible pair" case.

## Deviations
- **One-item check:** ran as the first steps of job 1719885 rather than as a separate foreground job, because the A100 queue had about 150 pending jobs.
- **Earlier smoke job:** 1719783 was cancelled while still pending; it has no log, and no smoke screen output exists. `jobs.jsonl` still records it with rc 0 and 0.33 GPU-h, which presumably counts the `sbatch --wait` waiting time rather than GPU use.
- **Screen granularity:** the screens are per-layer, per-option tables computed with FP16 attention and summed over layers. They are not recomputed inside each config's quantized model.
- **Pair rule details:** pairs are ranked by the smaller relative disagreement. The gate requires at least one read layer among the differing layers. The prereg left both points open.
- **Known-answer pass threshold:** read as 0.20 − 0.05 = 0.15. The result fails under either reading.
- **Not run:** the judge runs, the alignment arm (apart from its one-item smoke), and the calibration-split rows of the pair members.

## Files changed outside the experiment
New files only: `search/tests/rloop/e0043_common.py`, `e0043_screen.py`, `e0043_judge.py` (copies in `code/`); one dated pointer line in `search/PROJECT.md`.
