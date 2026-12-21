**Run the Q9 experiment first, with a representable starting checkpoint and a common reference.** It is the strongest feasible test of whether reducing repeated quantization pays for itself within HX1017’s memory budget. Keep D4 as the mechanism diagnostic. Change how D4F is compared before treating it as a contest result.

### What the evidence supports

E-0185 establishes a worthwhile opportunity. Removing all write residuals recovers 0.0205 of 0.0211 nats/step, while correcting only the first write recovers essentially nothing. The causal projection also fails despite capturing substantial read energy. Reducing the number of residual injections is therefore a sensible next intervention. The existing results cannot establish how much periodic encoding will recover. (`E-0185/results/finding_exp1.md:14–31,50–52`)

Q9 is especially attractive because the proposed layout preserves every HX1017 width. D4F downgrades 305 heads and raises the allocator’s estimated cost 4.3-fold. The CPU ledger also establishes that WB collapses into HX, so another WB run adds nothing. (`E-0187/log.md:16`, `results/bytes187.json`)

### Two changes before the contest

1. **Make Q9’s initial checkpoint physically realizable.** `code/hook187.py:19–22` starts from the full FP32 effective deployed state, including all eight PW contributions. Q9 immediately repurposes their storage and carries that effective state without encoding it until its first commit. A packed implementation needs somewhere to retain that checkpoint. Encode the effective state once at the boundary, charge its error, and apply the same initialization to Q1. Alternatively, start Q9 before the scored window and reach the boundary through its own committed representation. Verify reconstruction from the actual checkpoint and pending tuples at every smoke step. The present simulation gives Q9 a free initial checkpoint precisely where E-0185 found that residuals can persist.

2. **Compare D4F and HX against the same EX trajectory.** `code/mkspecs187.py:5–8,30–39` creates a separate EX from each plan’s deployed boundary state. Subtracting those KLs compares damage accumulated around different targets. Pairing histories cannot remove that difference. Save HX-EX reference logits for the funded jobs, or run the funded intervention from the same boundary state with an explicit conversion. Keep R0F versus D4F as the within-width diagnostic. Also freeze the gain as `KL(EX || HX) − KL(EX || arm)`, consistent with E-0185. The literal inequality in `step.md:23` reverses the improvement direction if applied to raw KL.

### What the ideas round changes

- **Outside:** Take Q9. [PACE §5.1](https://arxiv.org/html/2610.29545) already charges a decode buffer and shares keys across value heads. [LeapQuant](https://arxiv.org/pdf/2609.38166) also establishes periodic encoding. The open question is whether replacing PW propagation with this particular compact replay layout wins against mixed-width quad at the same budget.
- **Decision:** Keep the instrumentation, but reserve the \(1/p\) claim. Q1 versus Q9 changes both encoding frequency and FP8 pending-value error. D4 versus HX keeps PW semantics and better isolates the intervention. A failed D4 rejects its practical benefit at that period, without identifying whether correlated residuals, phase, or changed injection energy caused the failure. Add the phase control if that distinction becomes consequential.
- **Design:** Defer rolling checkpoints. The cheaper Q slot establishes a capacity advantage over the proposed BF16 layout, but leaves the separate hypothesis about protecting recent writes unresolved. Revisit it if Q9 shows excess damage immediately after commits.

Finally, the proposed Triton latency measurement is useful for screening. Equal measured memory and hardware qualification still require packed peak bytes, added operations and comparative tok/s under `CHARTER.md:22–27,95–98`. A simulated FP32 carry and a 10% microbenchmark threshold cannot establish those claims.

```text
next: change the step: run Q9/Q1 with a representable boundary checkpoint, retain D4, and score D4F against the common HX-EX reference.
why: E-0185/results/finding_exp1.md:14–31 shows repeated write damage is recoverable. E-0187/log.md:16 shows Q9 preserves widths while D4F downgrades 305 heads.
test: Extend the existing 40-write smoke with checkpoint-only reconstruction, then run the seven HX jobs (~2.1 GPU-h) and four corrected funded jobs (~1.2 GPU-h), plus smoke and reference overhead. Q9 beating HX and Q1 supports compact deferred replay. Q9 beating HX alone leaves the mechanism unresolved. D4 winning while D4F loses motivates a calibrated period-versus-width allocation. Neither replay arm winning weakens the case for pursuing this codec.
blocker: code/hook187.py:19–22 gives Q9 an unencoded initial effective checkpoint. code/mkspecs187.py:5–8,30–39 gives D4F a different EX target. Both prevent the proposed equal-byte contest interpretation.
```