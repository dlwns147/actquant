**Keep the mechanism question in 6d, but change the intervention before spending the generation budget.** Measure the two error components along the same HX trajectory, then selectively remove their accumulated contributions from the readout. This would establish which error actually prolongs reasoning and give a stronger basis for choosing a storage rule.

### What the records establish

Step 6b is compelling evidence for investigating arriving error. On identical prefixes, subsequent HX writes added 1,422 tokens [1,091, 1,743]. The already-stored GDN error shortened generation by 485 tokens [205, 760], and the KV contribution was negligible (`results.jsonl`, r51).

The existing evidence cannot distinguish churn from increment loss. Q9 improved forced KL from 0.0213 to 0.0089, yet increased caps by 3.3 percentage points [1.1, 5.5] against HX (`results.jsonl`, r9, r44). Its measured two-bit read-error ratio was 0.94 on T and 1.20 on S (r31). Deferral changes both the frequency of re-rounding and the size of the increment being rounded. The age analysis is also inconclusive (`log.md:197`).

The literature supports investigating this mechanism. [LeapQuant](https://arxiv.org/abs/2609.38166) is the relevant deferred-write comparator. [LoReS](https://arxiv.org/abs/2611.01864) already combines decay-sensitive allocation and stochastic rounding. The [bf16 reasoning-length study](https://arxiv.org/abs/2611.12127) establishes the importance of rounding for verbosity. The distinctive contribution available here is identifying which component of arriving error causes the behavioral failure.

### Why the proposed split needs a change

The identity in `step.md:6–7` is correct. The problem arises when CON and INC become independent recurrent codecs.

Consider a scalar on a unit-spaced nearest-rounding grid, with \(aO=0.49\) and \(\delta=0.02\). Then

\[
e_{\rm con}=-0.49,\qquad e_{\rm inc}=+0.98,\qquad e=+0.49.
\]

The increment component is twice the entire error. A tiny increment crossed a rounding threshold. It was amplified, not swallowed. The two components cancel substantially.

The deployed implementation adds another interaction. `code/replay187.py:87–93` fits the grid from the input before applying the two-bit dither. Using the same phase in both calls still permits different fitted grids. INC therefore includes changes to the representation of existing content caused by the increment.

Once the proposed arms feed their own altered states back into the next write, they also change subsequent fits, threshold crossings and error cancellation. Their generation contrast can identify which artificial recurrence performs better. It cannot reliably establish the proposed physical explanation for HX.

### Cheapest decisive sequence

1. **Extend M0 on the existing recorded inputs.** Maintain the true HX state and accumulate both contributions using the same HX gates and writes:
   \[
   C_t=A_tC_{t-1}+e_{\rm con,t},\qquad
   I_t=A_tI_{t-1}+e_{\rm inc,t}.
   \]
   Start both at zero at the boundary. Separately accumulate queue rounding error. Verify that their sum reconstructs the HX-minus-exact effective state on identical inputs, respecting the pre-encode read timing in `code/hook187.py:3–5`.

2. **Measure cancellation and grid sensitivity.** Report the two projected squared norms, their signed cross term, and the reconstruction residual. Repeat the attribution with the actual full-write grid frozen for both calls. If dominance reverses, grid refitting is itself the mechanism to investigate. If cancellation is large, abandon the simple component-size interpretation.

3. **Use generation for causal removal.** Keep HX updating normally inside each arm. Subtract either accumulated contribution from its read before normalization, using that arm's own inputs. Retain the HXs parity test and include a queue-preserving control with both matrix contributions removed. ST makes subsequent operations exact, whereas the proposed arms retain FP8 queue errors (`step6b*.md:32–33`, `code/hook187.py:3–7`). That control establishes how much of the 1,422-token effect the matrix can explain.

4. **Decide from rescue.** If removing churn rescues substantially more length, advance LAZY. If removing increment error wins, investigate increment preservation, including signed bias versus variance. If neither alone rescues length but removing both does, investigate interaction. If even removing both fails, prioritize queue error before changing the matrix codec. Retain the direction-refresh intervention from i4 design as the next discriminator if error magnitude and behavioral rescue disagree.

The 6c result should inform the intervention window when all four batches are scored. It cannot substitute for this component test.

### What to retain from the ideas round

- **Outside:** Keep lazy decay as a conditional engineering candidate. Measure actual saturation-triggered refits immediately. A head-wide refit on any saturated element could eliminate its intended advantage.
- **Decision:** Keep the held-grid alternative as a diagnostic control. The innovation hypothesis remains plausible, but minimum one-step variance does not establish minimum reasoning length.
- **Design:** Adopt its shadow-state intervention now. Defer the additional direction and amplitude arms until the component experiment identifies a reason to run them.

I would also remove the rule that automatically retires LAZY whenever aggregate read error fails to improve (`step.md:13`). Q9 already demonstrates the weakness of this surrogate for the behavioral endpoint. Aggregate read error is useful for diagnosing the construction, but insufficient to veto a mechanism supported by generation.

Any eventual engine candidate still owes measured equal bytes, added operations and throughput under `CHARTER.md:22–23` and G-97. The proposed scalar accounting is appropriate.

```
next: change the step: preserve HX recurrence, attribute accumulated matrix and queue errors on common inputs, then selectively remove their readable contributions in generation.
why: results.jsonl r51 establishes a +1,422-token arriving-write effect. r9, r31 and r44 show that lower forced error does not establish behavioral improvement. code/replay187.py:87–93 and code/hook187.py:3–5 expose grid and queue interactions.
test: extend the planned ~0.3 GPU-h M0 with reconstruction, cross terms and frozen-grid attribution. If stable, run paired removal arms and a queue-preserving control, profiling first against the proposed ~3 GPU-h estimate. Churn rescue advances LAZY, increment rescue redirects to write preservation, joint-only rescue identifies interaction, and absent matrix rescue redirects to queue error.
blocker: step.md:9–21 feeds each isolated component into a different recurrence and compares against an exact-after-boundary ST control. The resulting contrast cannot uniquely attribute HX lengthening to churn versus lost increments.
```