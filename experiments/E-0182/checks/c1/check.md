**The primary ranking result recomputes correctly.** I found an error in the deployed-byte accounting and two overstatements in the interpretation.

### Independent recomputation

I checked all 1,200 generation rows against the 200 common item IDs. Every arm uses seed 182001 and cap 16,384. The forecast and item-file hashes match the finding.

| Arm | Missing exits | Structure losses | Mean tokens |
|---|---:|---:|---:|
| HX1017 | 124/200 | 2/40 | 12,326 |
| A | 143/200 | 7/40 | 13,487 |
| B | 142/200 | 8/40 | 13,240 |
| C | 131/200 | 4/40 | 12,520 |
| D | 154/200 | 10/40 | 14,045 |
| AB | 155/200 | 13/40 | 14,226 |

All reported pairwise differences and discordant counts agree with the raw rows. An independent 4,000-resample paired bootstrap reproduced the resolution decisions. The additivity estimate is −3.0 pp, with CI [−9.5, +3.5].

Recomputing forecast signs against the recorded resolved pairs gives the following results.

| Cost | Exit /12 | Swap-only /8 | Structure /5 |
|---|---:|---:|---:|
| C2n | 10 | 7 | 5 |
| C2q | 10 | 6 | 5 |
| Eq8 | 10 | 6 | 5 |
| Gsigned | 8 | 5 | 3 |
| Gdiag | 7 | 4 | 3 |
| C5 | 2 | 2 | 0 |
| flat | 2 | 2 | 0 |
| C5q | 2 | 2 | 0 |
| flatq | 3 | 3 | 1 |
| F3 | 11 | 7 | 5 |

This confirms the frozen conflict-rule outcome. The F3 means and deltas also reproduce from all eight probe files. Its disclosed post-hoc limitation remains.

### Problems

1. **Deployed bytes are overstated by 92 B per sequence.** The actual E-0180 implementation allocates one shared int32 counter per row and advances it after the last layer (`../E-0180/code/d170.py:68,72,124`). The ledger reports 4 counter bytes per row (`results/ledger/ledger_A_dm1.json:14`). Consequently the deployed total is **6,997,764 B**, and the gap to the DP cap is 604 B. Equal-byte comparability survives.

2. **The local-optimum claim exceeds the evidence.** `code/mkplans182.py:3-4,25-29,57` deliberately selects cost-disagreeing exchanges. These are a selected panel, and C's exit difference remains unresolved. The data establish five worse point estimates on this panel.

3. **The historical 63 pairs use a different resolution rule.** `code/ana_s1_182.py:48,58` uses hardcoded exit rates and an absolute two-percentage-point threshold. The 63 pairs therefore cannot be interpreted as bootstrap-resolved pairs under the current rule.

### Remaining limits

The step-1 summary supports the reported residual statistics, rank correlations and 2.35× readout-error ratio. The underlying per-layer replay outputs are unavailable locally, so I could not independently reconstruct the propagation identity or exact reproduction check. The GPU-hour breakdown is approximate.

All three post-exit structure failures hit the generation cap. The five resolved structure pairs are exactly the five resolved structured-prompt exit pairs. This supports the finding's caution about instruction retention.

I inspected records only, without executing experiment code or changing files.

```text
verdict: problem
level: recomputed
problems: [finding.md:6 shared counter counted 24 times; finding.md:31,53 selected swaps do not establish random-exchange local optimality; finding.md:14 historical pairs use a fixed 2 pp threshold rather than paired-CI resolution]
settle_by: Instrument one HX1017 DM1 ledger run to measure the allocated TT and SB storage, accounting for aliasing, alongside engine arrays; approximately 0.01 GPU-h.
```