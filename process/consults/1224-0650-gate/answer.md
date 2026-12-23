## A. What keeps thinking open?

**My leading hypothesis is that the 22 heads retain evidence that the current reasoning task is unfinished.** Earlier doubts, alternative approaches and requests to verify remain readable after a solution has superseded them. At a possible stopping boundary, this stale evidence competes with recent evidence of completion. Shortening memory lets the latest conclusion prevail.

The strongest rival is **content-independent sharpening**. Removing persistent background changes the direction of the normalized head output, increasing the influence of recent writes. This could strengthen whatever the local context favors, including continuing at ordinary tokens and closing at boundaries.

Both explain the opposing signs. The aggregate statistics alone cannot distinguish them. E-0191 already weighs against a simple confirmation counter.

## B. Decisive experiment

Use fresh, forced exact histories. Define candidate positions beforehand by the top 1% of exact closing probabilities within each text after 2,048 tokens. Separately sample ordinary positions and paragraph boundaries matched for elapsed time.

For each carrying head, decompose its exact matrix into contributions from individual writes propagated through subsequent native decay and key overwrites. Preserve the eight-write queue. Label earlier spans, blind to intervention outcomes, as unresolved doubt/checking, settled conclusion, or ordinary derivation.

At each candidate, branch from the identical exact prefix:

1. Exact.
2. Full L22 replay.
3. Remove only the contribution lost under L22 from doubt writes.
4. Likewise for conclusion writes.
5. Likewise for ordinary writes matched on age, layer and magnitude of the resulting query read.
6. Restore the doubt contribution in the attenuated state.
7. Replace it with an equal-read-norm contribution from a settled span.

Measure paired changes in closing log odds, closing versus rechecking-token log odds, and ordinary-token KL. Bootstrap prompts. Repeat with age bins 9–32, 33–128 and >128 writes.

Require the full local state patch to recover ≥70% of replay’s candidate effect before interpreting content. Otherwise investigate earlier downstream propagation.

**Evidence for stale doubt:** doubt removal recovers ≥⅔ of the local effect, restoration reverses ≥½, and matched ordinary removal recovers ≤¼, with the doubt–ordinary CI above zero. Sharpening predicts comparable effects at matched read magnitude regardless of provenance.

## C. Accuracy-free prediction

Screen all 768 heads by their signed candidate log-odds response to standardized old-memory attenuation. Separately estimate each plan’s weak-update and residual damage using excess derivation-token NLL and future-query-visible write error. E-0185’s oracle rank-eight removal recovered 87% of KL damage. Its past-query approximation failed.

Cost at 32 × 8,192 tokens is approximately 201 million head-intervention replay tokens, before batching. Screen first with gradients, then validate leading positive and negative heads individually.

Freeze the rule and predict **both** early progress and free finishing for a previously unevaluated, independently supplied equal-byte plan, on fresh prompts. Require correct directional predictions with paired CIs excluding zero. Known plans are retrospective checks. W5S’s improved forced closing odds and worst free finishing make a closing-only rule untenable.

## D. Prior work

[Forget Faster](https://arxiv.org/abs/2611.40077) establishes shortening benefits. [Cannot Forget](https://arxiv.org/abs/2612.29580) establishes rounding-induced stalling. [DAMP](https://arxiv.org/abs/2608.27513) ranks persistence. All leave unresolved the signed, content-specific benefit of forgetting alongside damage from weakened writes.

## E. Unsupported claims

- `long194.txt` lacks a matched head-substitution control.
- 95% combines completed answers and forced boxes across three plans.
- Gold stability concerns 136 surviving texts at 8,192 only.
- The 22 alone actually give +14.0 points. +12.5 is the factorial main effect.
- **HX1017’s root cause remains unproven pending prospective prediction.**