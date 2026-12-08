**What changed.** The pruning-axis tests were redesigned so they can return a verdict and now judge a real allocation choice, not a layer count.

**Question.** Does key-channel pruning (ThinK) remove some of the noise from low-bit key quantization, and does a mask built from other documents' queries beat the document's own full-prompt mask?

**Result.** We run two separate tests of about 1.5 GPU-hours each. Both replay the real decode cache. The first freezes a joint choice of key bit width and prune depth, and compares it with a simple policy under the same per-layer memory cap, with the final mask switched on and off. The second compares a transferred-query mask with the mask from the document's own full prompt, and checks whether it changes which option wins under the cap.

**Why we think so.** Reasoning only, from reading the cache code. No paper we verified studies either effect.

**What would prove it wrong.** The joint choice gains under 3% over the simple policy, and the transferred mask is within 3% of the full-prompt mask.

**Disagreements.** The reviewing model wanted the oracle and layer-count rules replaced. We accepted that, and kept leave-one-document-out calibration.

**Next.** Run both probes, then test any surviving rule on fresh items against knapsack and grid. We don't know yet whether the effect exists at the 3-bit keys the search usually picks.

_Written by claude, checked by codex._
