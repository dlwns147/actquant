**Run the small cross-model test, but change what it discriminates.** The most useful question is whether a *small, fixed-budget* read subspace explains disproportionate state damage across architectures. Choosing each model’s rank to capture 80% of future-read energy risks building the desired result into the intervention.

### What the evidence supports

- `experiments/E-0185/log.md`, r42, shows that rank 8/128 captured 80% of future-read energy using only 3.2% of residual energy. Oracle removal recovered 87% of full-removal KL improvement on the thinking window. That is a strong positive control.
- The same notebook, r40, shows the important limitation. Even the read-energy oracle failed the plan-level allocation test, and causal read energy barely predicted Fisher-weighted sensitivity across layers. The central obstacle to G-80/G-81 in `process/goal_sources.md` is translating read exposure into decision-relevant width cost.
- The 22:17 amendment in `experiments/E-0185/log.md` withdrew the in-codec directional claim because correction energies differed by 23%. E-0186 should incorporate that lesson immediately.

Existing results establish the GDN reference but cannot answer the Mamba question. The user's explicit request in `step.md` justifies this small investigation before further allocation work. The blind ideas round has no completed `answer.md` files yet, so its alternatives and dispositions cannot be assessed.

### Change the experiment

1. **Separate concentration from consequence.** Keep rank-for-80% as a descriptive measurement. Make the primary intervention rank a fixed fraction of state dimension, initially 1/16 as in E-0185. Report captured read energy, removed residual energy and KL rescue separately. An adaptive-rank oracle can remain a secondary diagnostic.
2. **Use the transported future reads.** For Mamba-2, construct the read Gramian from \(g_{t,s}=(\prod_{u=t+1}^{s}a_u)C_s\), with the actual head/group mapping and verified first consumer. For GDN use the corresponding delta-rule transition products. Fix the same 64-read horizon as E-0185. Mean decay alone misses the interaction between persistence and read direction.
3. **Match actual correction energy.** Give X, R and Xw one attainable per-head, per-write budget across arms. Verify achieved energy and define whether corrections enter the next recurrent write. Start all arms from the same exact prefix and verify F reproduces EX within the numerical floor.
4. **Stage the spending.** Start with Qwen and Granite, four histories each at 4 bits, using the proposed 256-token windows. This is 8 of the proposed 144 model-history-width combinations, roughly 6% of the replay workload before fixed overhead. Measure throughput before committing the remaining budget. Expand to Nemotron and 2 bits once the harness and damage denominator are informative.

### Interpret the outcomes

| Result | Decision |
|---|---|
| Qwen passes and Granite passes at fixed rank | Replicate on Nemotron. Pursue a shared transported-read model, retaining a separate downstream sensitivity term. |
| Granite needs much higher rank but adaptive X succeeds | Read geometry generalises, while cheap low-rank protection may be architecture-dependent. |
| Granite has concentrated reads but X fails against matched controls | Investigate recurrent requantisation and downstream sensitivity before attributing the difference to delta-rule erasure. |
| Qwen fails or F barely improves KL | Resolve harness transfer or measurement sensitivity before interpreting cross-model differences. |

A negative Mamba result cannot establish that GDN's erase operation causes the difference. Architecture, trained weights, read geometry and codec response all change together. A cheap follow-up is to recompute the GDN Gramian on the existing recorded trajectories with the erase factor omitted, holding queries and scalar decay fixed. This isolates its contribution to **read concentration**, though it cannot establish its causal effect on full-model KL.

```text
next: change the step: retain the cross-model pilot, use fixed fractional rank and verified equal-energy interventions, and condition expansion on the Qwen positive control.
why: experiments/E-0185/log.md r42 establishes strong low-rank oracle rescue, r40 shows that read energy alone fails allocation, and the 22:17 amendment establishes the need for achieved-energy matching. CHARTER.md §1.1 and process/goal_sources.md G-80/G-81 make predictive width cost the target.
test: Qwen and Granite, four histories each, 4-bit, 256 writes, rank N/16, six paired arms. About 6% of planned replay work plus setup. Shared rescue warrants expansion, diffuse reads motivate adaptive-rank diagnosis, concentrated reads without rescue redirect attention downstream, and a failed reference stops interpretation.
blocker: step.md Exp B cannot infer GDN-specific delta-rule causation from Mamba failure. Its adaptive rank also leaves the low-rank efficiency hypothesis untested. Neither issue prevents the revised pilot.
```