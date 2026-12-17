# PI draft (blind; written before reading codex.md)

Answer: yes, as the nearest prior and the strongest analytic comparator, but the goal is not "a better pruning score".
It is the quantization version of its question, where its three assumptions fail in a way our records already show.

## Candidate 1 (strongest): error-lifetime pricing for per-token re-quantized recurrent state
- Gap: 2612.12939 corrects a 2K importance with a gate-only exponential lifetime c(tau_h, W). Under per-token state
  re-quantization (GGA+PW) the error is injected every token (not a one-time removal), so cost grows as T^2 for T<<tau and
  T*tau for T>>tau (lht1); the lifetime that matters is that of the injected error direction under the delta-rule
  erasure (I - b k k^T), the read q, and downstream layers (lht1: tau depends on direction/read/downstream), not the gate
  decay; and the price depends on the target output length distribution (no universal T*).
- Model: per head h, width w: price_h,w(T) = lht1 C_T from one reference forward + one chunked adjoint on long traces;
  allocation = DP over heads minimizing E_{T~p(T)} sum price_h,w(T) under the bit budget, p(T) = the deployment's output
  length distribution.
- Differs from 2612.12939: predicts (a) gate-tau and effective tau disagree for heads with strong erasure / read
  misalignment (rank flips concentrated in layers 10-17, where p73 located the H7 failure); (b) allocation shifts with
  p(T) (short-output mix prefers 2K pricing, long mix the long one); 2612.12939's c(tau,W) is length-independent beyond W.
- Cheapest test: already E-0138 arms B vs C (B = its correction on 2K Eq. 8, C = adjoint on 16K traces); add the
  per-head comparison of gate tau vs adjoint-measured tau on the existing p76 traces (no new GPU beyond C's pass).
- Win/kill: C > B by > 2 SE on capped MATH at 4.45 bits, no loss on short items -> claim; B >= C -> their analytic
  correction suffices and our contribution narrows to the quantization transfer + KV interaction.

## Candidate 2: KV x state interaction term
- 2612.12939 prices state alone; p73 shows K3 KV shrinks layer 0-11 state costs to x0.15-0.30 (confounded per Codex
  reading). A joint price with the KV-induced read error is outside its model. Deferred by G-65 (state only first).

## Not proposed
- Re-running its pruning setting, or tuning c(tau,W): incremental.

## PI
```gaps
gaps:
- title: "Error-lifetime pricing for per-token re-quantized recurrent state: direction/read/erasure-aware lifetime and target-length-resolved prices instead of a gate-only exponential correction"
  root_question: "When recurrent state is re-quantized every token, is a head's long-generation cost set by its gate decay (as the analytic memory-length correction of 2612.12939 assumes) or by the lifetime of the injected error direction under delta-rule erasure, read alignment and downstream layers, and does pricing it per target output length change the allocation?"
  contribution: "Per-token state quantization error accumulates as T^2 / T*tau (not a one-time removal), and its lifetime is not the gate's; one long adjoint pass prices every head x width for any target length, and the length-matched plan beats the gate-corrected short-window plan at equal state bytes on capped long generation. Hybrid-model quantizers would stop transferring pruning corrections."
  source_type: "bridge (our observation x a paper's account)"
  source: "arXiv:2612.12939 §3.3/Eq. 9 + Table 3 (gate-only exponential correction, pruning); lht1 derivation (review_1 valid: tau depends on direction/read/downstream, T^2 vs T*tau); p73 (+17.9 from layers 10-17 swap); p72/p76 (long-trace JSD orders plans, 2K WikiText does not); p29 (Eq. 8 2K Spearman 0.93 with gate memory length)."
  thesis: "D1 state method; new: lifetime of quantization error in gated delta recurrences"
  hypothesis: "price_h,w(T) = lht1 C_T from one reference forward + one chunked adjoint on long non-bench traces; allocation = DP minimizing E_{T~p(T)} sum_h price_h,w(T) under the bit budget. Prediction differing from 2612.12939: adjoint-measured tau and gate tau disagree for heads with strong erasure or misaligned read, rank changes concentrated in layers 10-17; the plan shifts with p(T)."
  rival: "2612.12939's correction on 2K Eq. 8 (E-0138 arm B), same bytes, same codec; under it B >= C on capped MATH; our WIN excludes B >= C."
  estimand: "paired accuracy difference C - B on capped MATH at 4.45 bits/value, K3, split by output length"
  poc: "existing E-0138 arms B and C (fresh120 dev, seeds 6-9), plus per-head gate-tau vs adjoint-tau comparison on the 24 p76 traces from C's pass (no extra GPU); ~8 GPU-h already budgeted."
  win_kill: "WIN: C > B by > 2 SE, not worse on short items -> confirmatory prereg on untouched items; KILL: B >= C -> the analytic correction suffices, our contribution narrows to the quantization transfer and the KV x state term."
  secondary: "where the tau disagreement sits (layers, erasure strength b_t, read alignment)"
  arithmetic: "C's chunked adjoint on 24 x 16K traces ~2-4 GPU-h; dev accuracy per plan 120 items x 4 seeds; paired SE ~2 points from p73-sized effects (source: p73 swap)."
```
