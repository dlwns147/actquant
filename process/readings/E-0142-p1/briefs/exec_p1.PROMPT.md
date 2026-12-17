# E-0142 p1 — step 0 (batch 261218-0109-ChTN K2, C-0168): does an fp32 GDN state recover accuracy on 7 MB DB7 generations still open at 4K?
Basis: gates scouts/261218-0109-ChTN/gate_claude.md (K2 missing fact, else-branch) + gate_codex.md (design objections); DEC-1218-g.
Follows: Claude gate K2 cheapest measurement (QQ and FF only); grounding k2rebuild implication.
Differs: two arms only; RQ / QE / QK / QZ are not built.
Grounding: process/grounding/k2rebuild
Analysis: K2 claims accumulated content error in the low-bit GDN state (not the emitted text) drives 7 MB failures after 4K
(94-96% of wrong answers are 16K cap hits, obs p71; H7 vs DB7 traces diverge after ~2K, p72/p76). If an fp32 state rebuilt
from the same tokens (FF) does not recover >= 5 points over the carried deployed state (QQ), the damage is trajectory- or
KV-borne and no rebuild arm can help.
Derivation: none — the span FF-QQ is the gate's deciding fact; no derivation bounds it (grounding: cak1 gives no free-running bound).
Prediction: FF - QQ about +10 points (range +5..+20) on open-at-4K items (2612.11997: dense continuation on identical compressed
MATH prefixes 54% vs 19%); a null would point to retained KV / emitted text as carrier.
Added: none (two arms of the registered contest).
Contrast: QQ = resume from t0 = 4096 with the carried 7 MB P52DB7 GGA+PW state (codes, scales, PW queue as deployed); FF = rebuild
the GDN matrices in fp32 from the same 4096 tokens (prompt + generated) and keep fp32 state through the suffix. Both keep the
same K3 KV and conv state, same sampler, paired RNG keys, total cap 16,384.
Reference: the original DB7 generation from t0 (its finalize87 score) as a QQ consistency check.
Stop if: paired FF-QQ upper bound (95%, clustered by MATH item) < +5 points -> KILL-traj, write it, stop. Estimate >= +5 with
LB > 0 -> report and stop (the full contest is a PI decision). Otherwise report "unresolved" with the interval.
Executor: sonnet. Budget <= 3 GPU-h on gs15 GPUs 1 and 7 only (check `nvidia-smi --query-compute-apps` before each launch; no
co-location; never GPUs 3, 6, 0, 2, 4, 5). Smoke on one item first.
Setup check: QQ reconstruction of the carried state is bitwise / tolerance-equal to the live carried state at t0 on one item
(if QQ is rebuilt by codec replay, log it as state construction, not scoring, D-108); QQ continuation on 2 items reproduces the
original generation's next 64 tokens under the original RNG.
Work:
 1. Units: P52DB7 dev generations (120 items x seeds 6-9; W4 AWQ /SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16, K3 KV, GGA+PW
    at 7.00 MB; outputs under gs15 /SSD/actquant_rloop/E-0128/p52 or the E-0128 report's p52 rows). Eligible = no </think> by
    4096 generated tokens. Count per seed first; use seeds 6-7 (about 150 traces); no benchmark item outside this dev set.
 2. Run QQ and FF continuations to the 16,384 total cap; score with finalize87 (capped = 0).
 3. Report: eligible count; accuracy QQ, FF, original; paired FF-QQ with clustered 95% CI; cap-hit rates; split by MATH level and
    by original generation length bin; 5 transcripts where FF rescues and 5 where neither does (first 200 tokens after t0).
Write results/probes/p1.md (Korean) + report.md (status line first); answer first; differs/same per comparison. Commit.
Clean temp files.
