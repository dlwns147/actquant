**What changed.** The proposed test now asks whether skipped positions improve the choice of compression allocation from a fixed pool.

**Question.** C-0117 (whether compression rankings transfer across lengths) asks whether we can measure at a short physical length and still choose well for longer deployment prompts.

**Result.** Compare eight Qwen3-8B allocations under one 5.762-gibibyte cap. Both selection procedures use the same short tokens. One moves the tail to its long-context positions. Judge both choices on 128 fresh synthetic prompts that actually contain the intervening text.

**Why we think so.** Verified papers show that skipped positions can help models and attention indexers learn across longer distances. The claim that they improve compression rankings is reasoning only. We do not know yet whether the position change preserves the answer behavior that matters for selection.

**What would prove it wrong.** The two procedures choose the same allocation, or the skipped procedure’s choice reliably answers fewer dense prompts correctly.

**Disagreements.** The draft prioritized explaining a reversal between two allocations. The review favored testing whether the intervention helps rank a pool. The revised experiment measures both ranking agreement and the result of the actual choice.

**Next.** Check one instrumented query from each split to verify that rotary positions and physical cache offsets are handled separately. The full run is capped at 24 graphics processing unit hours.

_Written by codex, checked by claude._
