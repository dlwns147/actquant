**Keep the replay experiment, but fix the allocator before launching it.** The proposed HXQ allocator is guaranteed to return HX1017 unchanged, regardless of which law wins. This prevents the experiment from translating a better width model into a better allocation, the central deliverable of G-80 and G-107.

### 1. The allocation question already has an answer

`code/alloc187.py:31–57` starts at HX1017, whose cost is exactly 6,997,856 B. Its downgrade loop runs only when over budget. Its upgrade loop requires spare bytes. Neither can make a move.

I verified this on CPU using the actual `costs69.npz` and `bits_HX1017.npy`.

| Check | Result |
|---|---:|
| Starting bytes | 6,997,856 |
| Budget | 6,997,856 |
| Heads moved by proposed greedy | 0 |
| Best observed 2→3 upgrade benefit | 4.99e-6 |
| Cheapest 3→2 downgrade damage | 4.60e-7 |
| Bytes after exchanging those heads | 6,997,856 |

Even the existing p69 costs admit a profitable exchange, upgrading flattened head 741 and downgrading head 466. The proposed allocator misses it.

Use the existing H7-style multiple-choice knapsack DP with an exact byte constraint. Run the **same optimizer** on p69, POW4, PACE, the proposed laws and EMP. Keep HX1017 as the deployed reference. This separates improvement from optimization from improvement attributable to the cost model.

### 2. The replay is worth doing, with a stronger decision test

Stage 1 establishes a substantial equal-byte benefit for Q9. It does not establish the within-head width interaction. The 0.94 to 0.13 ratios come from different populations of heads selected by HX1017. Only 18 heads have 8 bits, versus 421 at 2 bits. The proposed counterfactual replay addresses that confounding directly. Existing records lack the values and boundary states needed to reconstruct it.

The strongest rival explanation is that **the conversion from local read damage to downstream damage is wrong**, even if the width law is excellent.

E-0185 `results.jsonl`, r40, already found:

- Causal prediction of read energy across layers reached ρ = 0.934.
- Fisher-weighted prediction across layers was approximately zero for causal and 0.195 for residual energy.
- Even the read-energy oracle preferred Wc over W+, opposite to the observed rescue.

That makes the proposed G-P rerun particularly valuable. Preserve it independently of which law wins G-L. If measured width response restores the plan ordering, the scaling assumption becomes a credible explanation for the earlier rejection. If every price still fails, prioritize downstream sensitivity and cross-layer pricing before further refinement of local error laws.

I also checked the proposed p69 anchors. All 768 own-width costs remain positive after the specified clipping and monotonicity operation. Zero weights are not the immediate problem.

### 3. Select laws by the allocation decisions they induce

Keep the contested-exchange score as a diagnostic. Add an allocation-level held-out test using the same replay files, at negligible additional GPU cost.

For each CAL-derived plan \(b_f\), compute

\[
J_{\mathrm{HO}}(b_f)=
\sum_h \omega_h D_{\mathrm{HO}}(h,Q9,b_{f,h}).
\]

Report its improvement over HX1017 and its regret relative to the HO-optimal plan, with paired history bootstrap intervals. Include EMP and SEP as actual competitors.

This matters because an exchange-sign winner can still make poor decisions at the allocation boundary. Conversely, a law can miss many nearly indifferent exchanges while capturing almost all attainable improvement. EMP uses information already collected by this experiment and is the strongest feasible empirical alternative. An analytic law should demonstrate either better transfer or a concrete calibration-cost advantage.

The subsequent forced panel remains necessary. This held-out objective still assumes the p69 conversion weights are correct.

### 4. Narrow the validation interpretation

`code/replay187.py:136–175` computes `rerr_par` for HX against EX. `code/val187.py:43–63` has no corresponding own-input Q9 parity measurement. Consequently, HX parity passing while Q9 validation fails cannot identify cross-layer drift as the cause. A Q9-specific replay discrepancy remains possible.

Record a small Q9 own-input sample alongside EX/R0 and check its replay before assigning that cause. The ongoing r11 tied-input diagnostic in `log.md:65–67` is relevant evidence. Also report an HX sensitivity excluding the boundary transient, because off-width HX incurs an extra initial re-encode while own-width HX does not (`replay187.py:121–129`).

The period-only and retained-write ideas can remain secondary. Stage 1 has already established a promising layout, and the funded-width result gives a strong reason to investigate width opportunity cost first.

```
next: change the step: replace the no-op HXQ greedy with exact-budget DP shared by all competitors, add held-out plan regret and Q9-specific parity, then proceed with replay and G-P.
why: code/alloc187.py:31–57 guarantees zero moves at the starting budget. A CPU check on costs69.npz found a profitable equal-byte swap. E-0185/results.jsonl r40 shows that accurate local read prediction can still reverse the observed plan ordering.
test: CPU-only allocator regression first, seconds. Require recovery of a profitable equal-byte exchange and agreement with exhaustive search on a small instance. Then use the proposed 3–5 GPU-h replay plus a small Q9 parity sample. If measured scaling restores G-P and improves held-out allocation, advance to the forced panel. If G-P still fails, prioritize downstream pricing. If EMP wins, retain it as the empirical baseline.
blocker: code/alloc187.py:31–57 cannot produce a changed HXQ plan at the exact starting budget. code/replay187.py:136–175 and code/val187.py:43–63 cannot isolate Q9 arithmetic from input drift using HX-only parity.
```