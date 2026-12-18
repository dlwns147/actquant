status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0154 (probe call p1)
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written: code/h154.py (capture harness v1), grad154.py (token-local gradient), calib154.py (Eq. 8 16K), freeze154.py, score154.py, breakdown154.py, launch/run scripts
- [x] sanity / known-answer checks: reference vs itself 0.0 exactly; exact repeat bitwise equal; token-local gradient vs single-token backward rel. error 3.9e-6 max (results/probes/p1.md)
- [x] gate (dispatch trace, same-plan control, cost): passed, the same-plan control marginally (p1.md "Gate")
- [x] full probe run: 21 plans x 4 streams, 5.5 GPU-h; frozen scores results/p1_scores_frozen.json (sha256 in .sha256), scored once
- [x] result: C_w Spearman 0.681 (Eq. 8 2K 0.638), paired difference +0.043 [-0.070, +0.126] -> unresolved by the brief's rule; details results/probes/p1.md
- (probe call: no lock, no launch.sh / finalize.sh, no per_unit.jsonl; those rules do not apply)

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Calls
- 2026-12-18 · p1 call (final): wrote harness + gradient + calib + scoring code under experiments/E-0154/code; smoke on stream 0; running 4 streams · files: experiments/E-0154/{code/*, jobs.jsonl, report.md, results/*}; nothing outside E-0154 changed (gs15 files under /SSD/actquant_rloop/E-0154)

## Breakdown and outputs
See results/probes/p1.md "Breakdown" (by stream, pair type, accuracy-gap size, layer group, token concentration, per plan). No generated outputs exist in this call (teacher-forced text streams); the signals are the per-token, per-layer arrays on gs15 `/SSD/actquant_rloop/E-0154/out/main_s0..3`. Examples: stream 0, positions 13,698 (" Truj" -> "illo") and 15,900 (" Vargas L" -> "los") carry 45 % and 25 % of C_w for P50D7 (layer-0 gradient norm 5,102 vs median 1.05).

## Deviations from the prereg
There is no prereg (probe call). Deviations from the brief are listed in results/probes/p1.md "Deviations": accuracy read once on stream 0 before the freeze (code test); Eq. 8 16K on the W16 model; clean rival not built; two PI-started extra jobs; same-plan control on stream 0 only.

## Audit findings
<!-- - Audit N finding k: rerun | corrected estimate <old -> new> | scope narrowed <how> | caveat | rejected — why -->

## Problems / what a fix round needs
- The same-plan gate was marginal (C_w differences of far-apart plans are about 2 SD of a rounding-size perturbation on one stream); pooling 4 streams gave stream reliability 0.93 (Spearman-Brown).
- C_w on a stream is dominated by 2-3 tokens with a very large layer-0 gradient; any follow-up on streams should decide how that is handled before scoring (no variant was added here).
- Capture speed 108 tok/s (replay-bound), below the SPEED RULE target; 8 streams would not fit 7 GPU-h.

## Cleanup
See results/probes/p1.md "Cleanup": deleted on gs15 out/dbg, out/smoke1, out/trial, h154_dbg.py, debug logs, and 31 GB gradient tensors (regenerable in about 3 min per stream); kept out/main_s0..3 (capture scores, Keep line), out/smoke2, out/det_s0, eq8_16k tables (copied to results/tables), streams, logs, code. Nothing of mine is running; GPUs 1, 2, 4, 5, 6, 7 released.

## p2 — do the dominant token positions cause C_w's wrong pair orders? (results/probes/p2.md)
No; concentration account dropped, cause open. Two fixed positions per stream (saved before accuracy) flip the pooled sign of D in 2 of the 12 wrong pairs (17 %) vs 3 of 97 right pairs (3 %); difference +0.136, plan-bootstrap [-0.089, +0.655], both flips involve P73HX0. In 10 of 12 wrong pairs R keeps the wrong sign; H has the sign of D in all 109 pairs and carries 82-85 % of |D|. H + R = D to 6e-17 and the pooled D equals the frozen values exactly. R is a diagnostic; nothing was tuned or proposed as a score.
