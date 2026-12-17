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
