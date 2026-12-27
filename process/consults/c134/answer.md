**Set each cap to the bytes PM-KVQ needs to reach a declared token length at its lowest KV width, with its 8-bit state intact.** This gives the strongest rival enough room to reach the same token count before prompt charges. The comparison asks whether joint lowering spends those bytes better. Freeze the lengths and cap formula before examining accuracy or cutoff rates.

\[
C(L)=8{,}400{,}000+14{,}600{,}000+4{,}672L\quad\text{bytes}.
\]

Dividing L40S memory by request count would require a serving setup with measured overhead and a concurrency target. A fraction of the menu’s memory range depends on the menu endpoints and an arbitrary fraction. An average bit width conceals the different byte costs of KV and state and requires a target average. Choosing a cap by the share of texts that hit it makes the budget depend on the workload and the policy used to measure that share.

| Reference length | New cap, decimal MB | Today’s cap, decimal MB | PM-KVQ token shortfall at today’s cap |
|---:|---:|---:|---:|
| 5,120 | 46.92 | 38.7 | ≈1,760 |
| 12,288 | 80.41 | 72.2 | ≈1,757 |
| 24,576 | 137.82 | 129.6 | ≈1,759 |

At each new cap, PM-KVQ has zero headroom at the reference length with all KV at 2 bits. Joint lowering has 7.6 MB of headroom at today’s 7.0 MB state footprint, or 8.8 MB at the all-2-bit state floor. Today’s caps sit about 8.2 MB below the new caps. Use unrounded byte values for enforcement and charge actual prompt KV inside the cap, counting the exact window once. The table gives nominal capacities before prompt charges.

**Use three shared caps, starting at 80.41 MB.** Run all 600 requests at each cap under the same output limit across cohorts, with joint lowering, PM-KVQ, and the strongest feasible static plan. Report pooled and per-cohort accuracy and memory cutoffs. Reference length defines the reporting groups and the three cap settings. Every request in a run receives the same cap.

**Strongest objection.** The rule privileges one rival’s memory layout and three benchmark-chosen lengths. It gives an interpretable comparison for this workload, while a real deployment’s budget depends on its measured memory pool and concurrency target.