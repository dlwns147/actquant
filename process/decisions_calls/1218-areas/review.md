I’d scout **shared value bases; periodic rounding and buffered updates; paired-world revision damage**. Each area asks a different mathematical question about mixed-precision recurrent state. Dense KV is paused, and G-65 limits this batch to state until a state method is settled.

| Area | Frontier gap and decision it could change | First-test cost and reading needed |
|---|---|---|
| Shared value bases | **Hybrid row 4, Plane (2612.02307).** Its STEP comparison uses different batch sizes and backends and caps answers at 128 tokens. Derive when basis truncation and coefficient quantization preserve the ordering of state-head precision choices over long generation. A certified ordering could justify structural state costs. A narrow certificate would bound where they can be used. | Refresh the Plane slice first to verify the codec, comparison protocol, and implementation availability. Start with proof review and matched-byte replay. Charge bases, scales, residuals, and workspace before any quality comparison. |
| Periodic rounding and buffered updates | **Hybrid row 3, PACE (2610.29545), with row 2, GGA+PW, as a control.** PACE reports a matched-state-byte reasoning gain, but the comparison leaves open which aspect of update timing produces it. Model error across a full rounding cycle to decide whether allocation needs a cost that depends on position in that cycle. | Refresh the PACE slice around buffer accounting and scratch memory. Use a proof review and a controlled replay at matched resident bytes. Keep this distinct from E-0139’s exact-replay versus one-step ranking question by testing whether the cycle changes the ordering of precision choices. |
| Paired-world revision damage | **Hybrid row 2, GGA+PW, and the limits suggested by 2612.13272 and 2612.11997.** GGA+PW leaves the cause of repetition and excess output length open. Derive when state quantization changes a later correction decision, then test whether that quantity adds information beyond horizon-adjusted costs and forward sensitivities. The answer would decide whether to include revision sensitivity in the state objective. | Refresh the two December papers and add their verified limits to the frontier before scouting. A proof review and paired long traces with held-out revision events would establish whether the model is worth testing on full generation. |

`decision.md` supplies no PI options for this batch. The proposed areas avoid the active horizon, residual-ranking, and backward-free price comparisons. The recorded tests retain priority under the Portfolio exception for “a registered decisive step, a validity repair or a run the user asked for.” G-65 governs this scout batch. D3 remains the outside start recorded in `RESEARCH.md`.

I could verify the packet’s frontier summaries and reported test status. I could not independently verify the cited papers, raw results, complete six-start history, follow-up counts, or whether a parked claim’s revival condition has been met. The first tests above are candidates for gating.

```decision_review
own: {choice: "shared value bases; periodic rounding and buffered updates; paired-world revision damage", why: "Resolve three state-cost decisions for D1: whether structural compression preserves precision rankings, whether update timing changes those rankings, and whether revision sensitivity adds predictive value. Refresh the cited literature slices, review the proofs, and gate matched-byte tests."}
ranking: []
reasons: {}
violations: []
missing: []
```