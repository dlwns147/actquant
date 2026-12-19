# E-0166 p1 — is the slow fall of the state error with bit width caused by the head's own re-rounding?
Plan step: 1219-1539-G_80 S1
Derivation: wlw1 A3
Open items: process/derivations/wlw1/derivation.md obligations 1-3 ("A small-update ratio with quadratic total residual rejects the crossing-based explanation"; signed propagation; readout gain) -> decides whether the first-power price may be used for an allocation
Advances: G-80 state cost model — prediction (the width law is the missing link's candidate)
Grounding: none — nearest published results are cited in process/derivations/wlw1/derivation.md feasibility (arXiv:2609.38169 Prop. 1; arXiv:2609.30950 decay-weighted high-rate allocation; Gray and Stockham 1993)
Analysis: in a full-network replay the direction error falls 1.6-1.9-fold per bit (experiments/E-0157/results/width_law.md), but that error also holds what other heads feed in. wlw1 step 3 shows that under a uniform phase one re-rounding residual is step^2 / 12 whatever the crossing rate, so the crossing argument alone does not give the first-power law. Common controls (the captured full-precision inputs) remove everything that is fed in.
Feeds: D1 state cost model — the width exponent of the price
Stop if: the replay of one head at its width does not reproduce the frozen reference (experiments/E-0163/code/ref163.py) value for value -> report and stop.
Executor: sonnet.

Where: gs15 container aqrl_main through `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. Folder /SSD/actquant_rloop/E-0166: cap/ holds the 12 captured 16K non-benchmark traces (per trace and layer: the recurrent layer's inputs of the full-precision-state run, W4 + K3), hard links to E-0165's files: READ ONLY, never change or write into cap/. code_E0165/ is the working trace-batched replay of E-0165: start from a copy. Any GPU that shows < 100 MiB right before launch (E-0165 may still use some).
Rules: never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; print no environment variables; kill only exact PIDs you started. No benchmark item, accuracy or score enters anything. No head groups. Do not commit.
Detached runs with START / EXIT stamps and submitted / eta / end lines in experiments/E-0166/jobs.jsonl (run_id starts with E-0166-). Smoke on 1 trace, 1 layer first.

Work:
 1. Sample 96 heads before any result: 4 per layer, random, seed 166, plus the five feedback heads 19/14, 19/15, 22/12, 22/16, 22/17 reported apart. Write the list with its sha256.
 2. Local replay with common controls, widths 2, 3, 4, 6, 8, fp32 reference, 12 traces, PW-S8 queue, prompt-end fit as in the codec. Measure at tokens 1,024, 2,048, 4,096, 8,192, 16,384 (and reads every 32 steps): (a) squared state error over squared reference norm; (b) tan^2 of the angle (as E-0157); (c) squared error of the head's projected, normalized read; (d) the same with only the old-tile rounding removed (queue error alone), so that own rounding = difference with the cross product kept.
 3. Drop per added bit of the log for each quantity and band (2->3, 3->4, 4->6, 6->8), per head, with a bootstrap over the 12 traces; and against the actual step ratio (mean row factor x column factor), not only against b.
 4. The residual of one re-rounding: its mean square over step^2 / 12 per width; the size of the per-token movement against the step (median and share below 1); the sum of the injected energies through the decay alone (no signed products) against the true accumulated error, i.e. how much the correlation of successive roundings adds or removes.
 5. Compare with the full-network numbers of experiments/E-0157/results/width_law.md on the same heads and widths (stat_*.npz): the part of the error that is fed in.
 6. Forecast check on held-out heads: for the sampled heads, take the 4-bit value as anchor and predict the other widths with (i) first power, (ii) squared, (iii) Eq. 8's own per-head ratio (experiments/E-0128/results/p52/calib152.npz), (iv) one common slope fitted on 48 of the heads and scored on the other 48, (v) a per-head forecast from quantities of step 4 measured at 4 bit only. RMSE of the log for (a), (b), (c).
Budget: 3 GPU-h. Write results/probes/p1.md (English, answer first, every number with its spread, GPU-h used) and a section in report.md. Remove your temp files, not cap/.
