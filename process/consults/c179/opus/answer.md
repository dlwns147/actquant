**A. Cause**

My view is that this is mostly forgetting, made by the codec instead of added by hand. Each write multiplies old content M by (1+a), and a is never corrected. That is the same as an extra decay. Its own half life is about 0.69 / |a| tokens: roughly 15 tokens at 2 bit and about 1,000 at 3 bit. W0's own half lives are 32 to 784 tokens. At 2 bit, every W0 head collapses to about 13 tokens. At 3 bit, the median head moves only from 115 to 103, but the slowest go from 784 to about 440.

Rounding noise adds a second loss. Per-write noise piles up over the head's own half life, so the share of old content that is pure noise grows with half life times noise. Both losses hit only the slowest heads. These are the heads that carry long-range "keep checking" content, and the uncut model already overthinks (cap .80 gives only 68.0).

The scale refit makes both losses grow with the norm of the state, so they are worst in long traces. The 8-bit state has neither loss, so it thinks longest. Fixing b and c does not help, because the effect sits in old content, not in new.

The fact that 41 closings came before any other cut puts much of the effect early in the text.

What each rival cause predicts for the three probes:

| Rival cause | 6 bit from start | 3 bit from token 2,048 | 3 bit for first 2,048, then 8 |
|---|---|---|---|
| R1, shrink a (gain ∝ a × half life) | ≈ XN | most of the gain (shrink acts while long traces run) | loses most of the gain |
| R2, noise build-up | small gain (noise is ~1/16 of 4 bit) | same as R1 | same as R1 |
| R3, early path (the first ~2K tokens set how long thinking runs) | — | little gain | keeps most of the gain |
| R4, conversion shock (later 8-to-low switch hurts) | — | ≈ XN | loses from the upward switch |
| R5, wrong correction constants | follows 6-bit b, c | — | — |

R4 is already weakened by the early closings. R5 is testable by swapping the constants between widths. XF4 ≈ XG is awkward for R1 alone, so noise likely carries part of the 4-bit effect.

**B. Score**

The thing to measure is the effect of a head's codec error on whether a free-running text ends within the length L. Label-free: the outcome F is "closed thinking and gave an answer by L", with no check of right or wrong. Texts that end are 97 % right, so a change in F is about 0.97 × the change in accuracy.

1. Sample N = 256 free texts at 8K under a base plan (XN). Keep the token draws and F for each.
2. Run one backward pass per text. This gives g, the gradient of each sampled token's log-prob with respect to every head's state at every token.
3. For head h, width w and start token s, compute the per-text sum
   ℓ1 = Σ_{t≥s} ⟨g_{h,t}, a_w · M_{h,t}⟩ (the shrink term), and
   ℓ2 = ½ Σ_{t≥s} σ_w² · ‖g_{h,t}‖² (the noise term, with σ_w² the measured noise per entry).
4. The score is Δ_h(w, s) = Cov_texts(F, ℓ1 + ℓ2). It is a likelihood-ratio (score-function) estimate of the change in finish rate, with a mean baseline and bootstrap error bars. Positive means the cut helps.

Fast heads score near zero because their M_t is small. Dear heads can score negative because their larger ℓ2 terms move F downward. Summing over W0 at w = 3, s = 0 predicts XG − XN directly.

Cost: one generation pass plus one backward pass covers all 768 heads, every width and every start token. Widths only change the scalars a_w and σ_w². I estimate about 2 GPU-h. KV units get the same treatment through gradients on their entries.

Why it should not fail as the old measures did:
- Hazard on given text measures only the direct effect with the text held fixed. The effect runs through what gets written, and only a free-text derivative sees that.
- KL measures how big a change is, not whether it points toward finishing.
- Single-unit free text is a finite difference on a binary outcome, one plan per arm (0.4 GPU-h, 3 points of error each). The score shares all texts across all heads.

**C. Search**

The price of a move becomes (bytes freed) set against Δ, and Δ can be positive. The rule "never lower before full" then no longer holds: any unit whose Δ is positive at s = 0 is lowered at once.

Under the cap, each unit chooses its width and start token to maximise Δ_h(w, s) − μ × bytes × tokens. μ comes from the cap itself: raise or lower it until memory peaks exactly at the cap, with no hand-set threshold. Widths only go down over the text. Because Δ is first order around the base plan, rescore once under the new plan and stop when the plan stops changing (two rounds should do).

**D. Prior work and what is ours**

- Faster decay of the state shortens thinking (2611.40077).
- Low-bit quantization changes the length of reasoning outputs ("Quantization Hurts Reasoning?", 2504.04823).
- KV compression aimed at reasoning (R-KV, 2505.24133).
- Score-function gradients (Williams, 1992).

Plainly, the mechanism is forgetting. What would be ours: no forgetting is added, and the measured codec law (a_w, σ_w) is the only lever. A label-free free-text derivative decides which heads gain from losing old content, from which token, and at which width, all inside one memory-cap search.

**E. First test (under 3 GPU-h)**

Compute Δ on 256 XN texts, then predict four results with no refitting:
- XG − XN (measured +14.8)
- XF4 relative to XG
- the sign for XW on puzzles
- the shuffled-name plan XP being worse

The test is dead if:
- predicted XG − XN is below +5 or of the wrong sign,
- fast heads score as high as W0, or
- bootstrap error bars on W0's summed Δ are wider than ±8 points.

My forecast: the signs come out right, the size is underestimated at about +8, and it passes the kill rules with about 60 % probability. Run the three probes from A next; I expect 3 bit for the first 2,048 tokens to keep about half of the gain.
