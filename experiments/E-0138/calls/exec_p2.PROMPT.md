# E-0138 p2 — First test add-on (batch 261217-2354-req-KSlo K1): is the gain from long traces a corpus effect or a horizon effect, and does a horizon-resolved price beat both?
Basis: review scouts/261217-2354-req-KSlo/gate_codex.md
Follows: both gates' design lines (gate_codex.md K1 design + repair; gate_claude.md K1 "split" point).
Analysis: arm C of p1 (Eq. 8 adjoint on 24 x 16K non-bench traces) differs from A in two factors at once: corpus (reasoning traces
vs WikiText) and horizon (16K vs 2K). Claude gate: add the 2K-truncated adjoint on the SAME traces to split them. Codex gate: the
lht1 price C_T is horizon-specific, but one accumulated adjoint loses the time index, so per-horizon prices need either
time-resolved contributions or separate future masks; prove that first, then contest the horizon price against B and C.
Derivation: lht1 A2 (review_1 scope: not certified for layers 0-6 under K3 on 16K, nor heads saturated at 2-3 bits; report the
cast-only floor per layer with every price).
Stop if: (1) the estimator check fails (masked-horizon price at T=16K differs from p1's arm C cost matrix by rank corr < 0.99 ->
fix or stop, no plans); (2) arms E and F give the same 4.45-bit plan as C on >= 95% of heads -> no decode for that arm.
Already measured: experiments/E-0138 p1 (running; results/probes/p1.md when done) answers whether 2K Eq. 8 (A), its 2612.12939 correction (B), the 16K-trace adjoint (C) or cap-probability prices (D) change dev accuracy; it leaves open whether C's effect is corpus or horizon, and whether a horizon-resolved price beats both.
Executor: sonnet. Budget <= 6 GPU-h, gs15 lanes not held by p1 runs (read experiments/E-0138/jobs.jsonl; never GPUs 3, 6).
Do not edit p1's files (code/calib138.py etc.): copy to code/p2/. p1's executor is still running; do not touch its runs.
Arms (same as p1: 4.45 bits/value = 6,998,368 B, K3, W4 AWQ, GGA+PW codec with PW, menu {2,3,4,6,8}, p1's DP code mkp138.py):
 E. Eq. 8 adjoint on the same 24 traces but each future-loss window truncated at 2048 tokens (corpus = C, horizon = A).
 F. horizon-resolved price: future-loss mask at two prespecified horizons T in {4096, 16384} (prefix losses only up to T after
    each write; separate masks, not one accumulated sum), plans F4 and F16.
Stage 2: decode E / F4 / F16 on the SAME dev items, seeds and scorer as p1 stage 2 (fresh120, seeds 6-9), paired per item vs C
and B (p1's results); cap-hit rate and wrong completions per arm, split by reference output length (< 4K, 4-8K, >= 8K). If p1's
stage 2 is not done yet, wait for it rather than duplicating arms.
Results, decided now: corpus effect = E within 1 SE of C and both beat A; horizon effect = C beats E by > 2 SE. Horizon price WIN
= F16 (or F4 on items with reference length < 4K) beats both B and C by > 2 SE, not worse on short items; else the horizon price
is not adopted. Write results/probes/p2.md (Korean) + append to report.md; answer first; differs/same per comparison. Commit.
