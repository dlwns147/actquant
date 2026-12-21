**Keep Q9 as the candidate, but repair and verify the packed implementation before spending the accuracy budget.** Then run the paired Q9 versus HX1017+quad comparison first. The stage-1 result justifies that experiment.

### The packed kernel currently drops the commit write

This is the decisive implementation issue. In `codeq/gdn187k.py:314–316`, the stored matrix receives the transformed checkpoint plus the oldest PW queue contribution. The Q9 benchmark uses a zero-valued queue (`code/kbench187.py:21–22,97–122`). Consequently, the ninth write's \(\beta kv^\top\) contribution is absent from the committed matrix. The hook includes that contribution.

The reported p=1 identity and D4 replay parity do not exercise this Q9 case. The proposed 64-token gate should catch it, but a cheaper deterministic test isolates it immediately.

Fix the Q9 commit path, including any re-encoding path that recomputes the matrix. Also reconcile the FP8 scale rounding order with `code/hook187.py:52–58`. The timing harness allocates unused queue and pending-factor arrays, so its allocation cannot establish the proposed packed byte count.

### What the evidence warrants

- **Q9 deserves free generation.** `results/stage1.json` shows substantial gains in both strata. D4 also succeeds, while D4F loses badly. Repurposing queue storage is the strongest feasible direction.
- **The accuracy gain remains unknown.** `results/prereg.md:5–11` uses short forced windows on histories selected for capping. E-0185's dev verdict found that roughly half the accuracy headroom came from finished-wrong answers. A 58% KL reduction cannot establish a 2–5 pp accuracy improvement.
- **The proposed published comparison is infeasible as described.** `../E-0177/report.md:7–11` places native STEP at 9.1 MB and PACE at 10.9 MB. PACE also used a different sampler and batch. Only GGA+PW has the cited 7 MB comparison. Establish the precise byte match before including it.
- **The proposed frozen items have already informed selection.** `../E-0178/report.md:25–30` used the 730 MATH and 546 Zebra items to reject B2. `../E-0181/results.jsonl` reused them for codec evaluation. Audit unused item IDs before freezing the verdict. If insufficient, explicitly label reused items as development evidence.

### Recommended experiment

Keep the full 16,384-token cap, paired item seeds, fixed K3 and W4, and the proposed task guard. Freeze the decode-start checkpoint and phase convention. Measure sustained throughput and actual packed allocations on the same GPU type for both arms. Staggering changes the codec trajectory and requires separate validation.

At the proposed rate, the two principal arms cost approximately **4 GPU-hours**. With discordance comparable to E-0185's 59/350, 1,276 pairs give an approximate 95% half-width of 2.3 pp. A small positive result may remain inconclusive.

Reserve the remaining budget for the actual G-80 deliverable. The measured width dependence and 5.9× commit error undermine a constant-injection \(1/p\) price. Test a width-dependent read-error model against the incumbent price on held-out histories before reallocating. The phase control remains useful for mechanism attribution. The overlapping-checkpoint alternative can wait until commit-local damage is demonstrated.

```text
next: change the step: repair packed Q9, verify commit semantics and bytes, then run paired Q9 versus HX first on audited items.
why: results/stage1.json supports Q9 at equal ledger bytes. ../E-0185/results.jsonl leaves accuracy unresolved. ../E-0177/report.md and ../E-0178/report.md invalidate the proposed control and freshness assumptions.
test: One synthetic nine-write cycle with zero initial state and only the ninth value nonzero, then two cycles with nonzero pending writes across all widths. Minutes, under 0.1 GPU-h. Failure requires kernel repair. Success permits the two-prompt parity and memory gate, then approximately 4 GPU-h paired generation. A win advances Q9 to matched controls and width modelling. A clear loss retires fixed-width Q9. An inconclusive result warrants no superiority claim.
blocker: codeq/gdn187k.py:314–316 with code/kbench187.py:21–22 drops the current write at Q9 commit. Native STEP and PACE at the proposed budget are unsupported by ../E-0177/report.md:7–11.
```