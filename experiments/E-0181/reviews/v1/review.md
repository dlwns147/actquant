1. **Step A repeats an optimization already disproved.** E-0171 explicitly tested psi reuse. LLVM already shares the hash, PTX instruction counts were identical, and timing was 2.819 vs 2.820 ms. Drop this variant and start from E-0171’s retained Markstein kernel. (`experiments/E-0171/results/probes/p1.md:15,32`)

2. **The proposed per-launch scalar can break correctness.** The encode counter is loaded from `TT + r`, so different rows can have different phases. Hoist only per row unless uniformity is established. Include mixed-counter rows in the equality test. (`experiments/E-0171/code/kernel/gdn126s_final.py:236`)

3. **A promising Step B candidate already exists.** E-0171’s precomputed psi table reduced quad state time from 27.0 to 21.0 ms and engine step time to 43.4 ms. It costs 100.7 MB globally and changes outputs despite matching every Python hash. Investigate that discrepancy and replay this candidate before designing new hashes. (`experiments/E-0171/results/probes/p1.md:34–35`, `experiments/E-0171/report.md`)

4. **Strengthen the bit-identical gate.** E-0171 observed one-ULP output differences even with equivalent arithmetic. Include its full output, codes, auxiliary state and queue digest plus synthetic comparisons before waiving accuracy evaluation. (`experiments/E-0171/results/probes/p1.md:33–35`)

5. **Use the strongest warm baseline and distinguish the two targets.** E-0171 measured optimized sustained rtn/quad at 4,679/3,795 tok/s. E-0170’s windows included compilation. The +10% kernel target answers the optimization question, but even optimized rtn misses the sustained 6,000 tok/s deployment goal. Report both gates independently, alongside measured bytes and added operations. (`experiments/E-0171/results/probes/p1.md:16,42–44`, `CHARTER.md:23,27`)

6. **Step B lacks an accuracy decision rule.** Prespecify what paired 200-MATH loss versus quad triggers rejection or confirmation. Reuse E-0178’s matching quad outputs where settings agree. Passing replay alone establishes improvement over rtn, not preservation of quad accuracy. (`step.md:7–9`, `experiments/E-0178/report.md`)

```text
points: [
  Drop previously disproved psi reuse and rebase on E-0171.
  Preserve per-row encode counters during phase hoisting.
  Evaluate the existing psi table before new hashes.
  Include complete kernel outputs in bit-equality checks.
  Compare warm optimized baselines and separate deployment throughput.
  Prespecify the paired accuracy decision rule.
]
would_start: yes after rebasing the plan on E-0171's measured results and retained kernel
```