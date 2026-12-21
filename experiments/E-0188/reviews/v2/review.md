**Run the funded 8-bit sidecar comparison first. Defer QERA until a bounded-memory recurrence reproduces its gain.** Stage 1 already identifies a promising implementable correction, but its strongest result depends on substantially more state than the proposed ledger assumes.

### What the records establish

- **QERA’s persistence question is already answered.** `code/hook188.py:250–252,361` transports the previous correction and subtracts the new removal, \(D_t=A_tD_{t-1}-dE_t\). A rank-\(r\) innovation does not imply rank-\(r\) accumulated state. Stage 1 carries a dense correction. Storing only the latest factors changes the algorithm. Moreover, `hook188.py:60` uses 64 past queries, whose runtime storage must also be funded unless already available.
- **The deployable sidecar is stronger than the proposal reports.** `results/stage1.json` gives SC8c recovery of **0.310 T / 0.296 S**, with absolute dKL of 0.00733 / 0.00531. These are the relevant measurements for the funded test. `code/lib188.py:175–182` establishes its cost as **520 B/head**, including scales, or 399,360 B across 768 heads.
- **The proposed allocation prices are unavailable.** `code/hook188.py:362–368` aggregates removal statistics over heads. Stage 1 measures whole-arm KL recovery, not marginal per-head KL gains at candidate widths. Using the evaluation histories to construct those prices would also compromise the held-out comparison.

### Cheapest decisive experiment

Use SC8c at \(m=4\) on all heads first. Its total cost is exactly 1,560 of E-0187’s 256-byte DP units (`../E-0187/code/alloc187.py:37`). This permits a clean comparison without inventing a head-selection model.

Run four paired arms on the existing forced windows:

1. HX1017.
2. Width-only DP at the full budget.
3. Width-only DP with 399,360 B withheld.
4. The identical reduced-width plan with SC8c enabled.

Arm 4 versus 3 measures correction benefit, 2 versus 3 measures donor damage, and 4 versus 2 measures the actual exchange. Verify the packed allocation against runtime storage. E-0187 already found a 96 B ledger discrepancy (`../E-0187/results.jsonl`, r10).

If correction benefit exceeds donor damage in both strata and the funded plan beats HX1017, advance to accuracy and throughput. If the correction survives but donor damage dominates, selective funding becomes a justified next question, using calibration-only width-conditioned prices. If the correction itself collapses at reduced widths, retire this configuration. An inconclusive paired interval warrants no directional claim.

For QERA, separately replay a single calibration history with rank-2/4 recompression of the **accumulated** correction, quantized factors and a funded causal read estimator. Compare against the dense shadow before allocating a full evaluation sweep. The existing equal-energy result, mObQ 0.31/0.26 versus mOB 0.53/0.46 (`results.jsonl`, stage 1), makes this particularly important. Native QERA’s advantage is sensitive to how much information it retains.

The outside read-time estimator was reasonably retired by its frozen gamma and parallel-oracle results. The value-side hypothesis failed its original half-F threshold, but SC8c remains a legitimate allocation candidate because its storage cost is explicit. Keep Q9 conditional. Forced-window KL is a mechanism screen under `CHARTER.md:8–29,54–58`, with equal-memory generation accuracy still required for the project claim.

```text
next: change the step: test all-head SC8c with matched donor and width-only controls first. Gate QERA on bounded-state replay.
why: code/hook188.py:250–252,361 accumulates dense D. results/stage1.json shows real SC8c recovery of 0.310/0.296 at 520 B/head per code/lib188.py:175–182.
test: Four paired arms on 8 T + 8 S histories, approximately 1.6 GPU-h by the proposal’s linear estimate, subject to shared replay overhead. Advance a net win to accuracy, investigate selective funding if donor damage dominates, retire the configuration if correction benefit collapses.
blocker: The proposed QERA factor ledger does not represent the measured recurrence, and code/hook188.py:362–368 does not supply the proposed per-head allocation prices. A loss under those assumptions cannot establish that the gains are merely bought bytes.
```