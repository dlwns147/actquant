**Keep the fixed-prefix intervention, but change the boundary and add a state-only rescue.** This is the strongest next step toward G-80. It can distinguish accumulated recurrent-state damage from damage introduced by subsequent writes, which would lead to different mixed-precision cost models.

### What the evidence establishes

The existing results justify moving from codec comparisons to mechanism identification.

- Exact state recovers 8.7 percentage points of accuracy over HX. A8 recovers 6.9 points despite retaining quantization (`results.jsonl`, r44, r49).
- HX produces 46 more repetitions of correct cells, with little measured increase in false statements. The estimated excess after reaching the grid is 1,043 tokens [799, 1,290] (`step6a_text.md`).
- The closing intervention already weakens the simple explanation that quantization suppresses closing directly (`results.jsonl`, r35, r38).

Together these establish a promising location for intervention. They leave open whether the model loses progress information, whether subsequent writes perturb its decisions, or whether earlier errors have already changed the continuation through another channel.

### Two changes that make 6b decisive

**1. Locate the actual intervention boundary.** `code/textfail187.py:39–56` processes the entire line before declaring success, then assigns `ts = p0 * sc`, where `p0` is the **start** of that line and `sc` converts character positions approximately to tokens. The proposed branch can therefore precede the assertions that qualify it.

Use the original generated token IDs to locate the end of the qualifying assertion or line. Reparse the truncated prefix independently and require that it passes the criterion before `</think>`. Recompute the paired excess, eligible count and 4,096-token restricted continuation lengths on existing texts. Inspect a small sample for hypothetical branches. Describe this population as having a consistent 80% grid, since the remaining deductions may still require work.

**2. Separate recurrent-state history from attention-cache history.** Forcing identical tokens through HX and EX does not guarantee identical attention KV. Earlier GDN errors can change later-layer inputs and cached keys and values. Consequently, ST − EX includes both recurrent-state and KV history. The proposed STORED verdict could direct the next investigation toward the wrong component.

Add a fourth arm using the existing `f32_from:SRC` action (`code/br184b.py:11–14,79–103`).

| Arm | Prefix KV | GDN at boundary | Subsequent GDN updates |
|---|---|---|---|
| EX | EX | EX | Exact |
| HX | HX | HX | Deployed |
| ST | HX | HX | Exact |
| SW | HX | EX | Exact |

With the same forced tokens and paired continuation seeds, estimate three signed differences in restricted mean remaining tokens.

- **HX − ST** measures the benefit of stopping subsequent quantization.
- **ST − SW** measures the benefit of replacing accumulated GDN state while retaining HX KV.
- **SW − EX** measures residual prefix-history damage through KV, assuming other persistent state is matched.

These differences telescope exactly. They are conditional intervention effects and may interact or cancel. Report them separately before considering shares. A smoke test should verify matching token boundaries, the copied GDN state, unchanged target KV and the first free sampling position.

### Decision rule

Drop the rule that a confidence interval crossing zero establishes H-TEXT. Thirty items and a truncated horizon can yield an inconclusive result even with meaningful damage. Freeze a practically meaningful equivalence margin using the corrected historical restricted-length excess. Require evidence of equivalence before ruling out a material state effect. A positive EX-on-HX versus EX-on-EX difference then supports a prefix-history explanation, although prefix length and remaining puzzle work also differ.

If the historical excess is largely beyond 4,096 tokens, change the horizon before launching. If it disappears after correcting the boundary, return to localization. If the state swap recovers substantial length, proceed to future-read decomposition. If stopping writes recovers it, investigate subsequent write errors. If the KV residual dominates, investigate how recurrent error propagates into attention memory.

### Ideas round

The decision to defer the restart-rate codec is justified. The measured flip difference is only +0.4 [−0.2, +1.0], and the paired length ratios show no right skew (`step6a_text.md`). This weakens the specific wrong-fact restart account without excluding lost verification progress.

The Gaussian-noise arm is also correctly deferred. Matching vocabulary-wide logit variance does not match perturbations at competing high-probability tokens or their temporal correlation. A negative result would leave substantial content-independent noise explanations alive. The state-only intervention offers a more actionable distinction at comparable cost.

```text
next: change the step: correct and validate the solved-token boundary, add EX-GDN-on-HX-KV rescue, and replace the null-to-TEXT rule with equivalence or inconclusive outcomes.
why: step6a_text.md shows excess repetition and apparent post-grid delay. results.jsonl r35/r38/r44/r49 establish state sensitivity without identifying the responsible memory channel. code/br184b.py already supports the missing swap.
test: CPU-only historical boundary and horizon audit first, then a one-item four-arm smoke. Full four-arm design is 960 rows, approximately 2.7 GPU-h by the proposal's linear estimate. Alternatively use three seeds per prefix for 720 rows at roughly 2 GPU-h. Distinguish subsequent-write, stored-GDN and KV-history recovery before choosing the next cost model.
blocker: code/textfail187.py:39–56 timestamps the beginning of the qualifying line using approximate token positions. step.md:13–19 conflates accumulated GDN and KV history and treats statistical uncertainty as evidence for TEXT. These prevent the proposed mechanistic verdicts.
```