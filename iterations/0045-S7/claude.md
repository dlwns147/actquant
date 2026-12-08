The full runs for E-0019 are running, so there are no results yet. The one-document smoke check passed, and both 16-document runs (held-out and J's selection documents) are past the 4.548 GiB arms. E-0019 tests C-0039: whether the knapsack's hidden-state error is lower than `s0le`'s along each position's competitor directions while its total error is higher.

**What runs.** A new probe, `search/tests/rloop/e0019_probe.py` (the prereg asked for it there; a copy is in `code/`), wraps the unchanged J evaluator. It records the input to the output layer at J's 512 scored positions per document, including the last prefill position. It does this for the 16-bit reference and for the knapsack and `s0le` at 4.548, 5.155, 5.357 and 5.762 GiB. The analysis (`code/analyze.py`) and figure script (`code/figs.py`) are written and were tested on the smoke output.

**Checks so far:**
- **Repeat run:** two passes of the 16-bit reference gave identical hidden states.
- **Gap rebuild:** gaps rebuilt from the captured states matched the evaluated logits at all 2,560 checked gaps, within the tolerance fixed before the run.
- **J against the archive:** the knapsack's J at 5.155 GiB on the smoke document was 0.03438, against 0.03487 in the archive (−1.4%, inside the 2% tolerance).
- **Random-noise check:** with random noise, the projected/total ratio was within 0.81 standard errors of the expected 5/4096. Error placed inside the span gave a ratio of 1.
- **Decision table:** test inputs give every intended outcome.

**Deviations:**
- Each document set runs as one job containing all nine passes, instead of nine separate jobs.
- J is recorded in two forms: against the 16-bit model's direct output, as the search archive stored it, and against the 16-bit pass through the same cache path, as the held-out archive stored it. Sanity test 4 compares each arm with the archive that used the matching form.

```exec-report
status: running
gpu_h_used: 0.15
results_dir: experiments/E-0019/results
sanity_test_passed: true
infeasible: false
deviations:
  - "FP16 and all eight arms run in one job per document set (two jobs) instead of nine separate jobs; each arm is still its own evaluator pass."
  - "J is recorded two ways: J_eval (evaluator JSD vs the dense HF FP16 teacher, the search-archive definition) and J_ref (JSD vs the FP16 reference pass through the same cache path, the ctxfid-archive definition); sanity 4 compares each arm with the archive of matching definition."
changed_files_outside_experiment:
  - search/tests/rloop/e0019_probe.py
summary: "One-document smoke check passed (512 positions aligned, 0/2560 gap-reconstruction violations, FP16 self-difference 0, knapsack 5.155 J within 1.4% of archive); full held-out and selection runs launched detached on L40S and are running."
```

~~~brief
**What changed.** The prose test E-0019 (does the knapsack's error avoid each position's answer-versus-competitor directions?) has started. The pipeline is checked on one document, and both full 16-document runs are in progress.
**What was run.** The existing J evaluator (divergence from the 16-bit model on 4,096-token gov_report prose, scored on the last 512 positions) runs unchanged. A hook records the hidden state that feeds the output layer at exactly those positions. This is done for the 16-bit model and for the knapsack and the J-search pick at 4.548, 5.155, 5.357 and 5.762 gibibytes (GiB). The primary set is J's 16 held-out documents. J's 16 selection documents are the secondary set.
**Result.** None yet. The jobs are running, and the comparison numbers come once they finish.
**Checks.** On one document: two runs of the 16-bit model gave identical states. Logit gaps rebuilt from the recorded states matched the evaluator's logits within the tolerance fixed before the run, with 0 of 2,560 gaps outside it. The knapsack's J at 5.155 GiB was 1.4% below the archived value, inside the 2% limit. The random-noise and decision-table checks passed. Deviations: one job per document set instead of nine separate jobs, and J is recorded in both of its archived forms.
**Caveats.** Sanity test 4 (J on all 16 selection documents within 2% of the archive) can only be judged after the selection run finishes. On the smoke document the gap to the archive was already 1.4%, close to the limit.
~~~