**What changed.** E-0028 (packing-swap reversal screen) was rerun with the keys to move chosen specifically to widen the answer block's key range. The best widening this achieved was 1.139 times, against a required 2 times. The 2-bit-key allocation stayed behind the 4-bit-key allocation in every layout.

**What was run.** The run used 100 new synthetic key-value lookup prompts of about 16,000 tokens on Qwen3-8B. It compared two allocations at the same memory of about 5.76 gibibytes:
- 4-bit keys;
- 2-bit keys with more 4-bit weight layers.

Both used 4-bit values. Each prompt was scored in three layouts: no swap (the baseline), extreme keys moved away from the answer's block, and extreme keys moved into it. In each layer, 8 tokens were picked one at a time. Each pick was the token that most widens the answer block's key range, in the quantizer's own rotated coordinates. The choice was made once from the unquantized model and reused for every allocation and layout. The widening was checked on the first 10 prompts before the other 90 were scored. There was one greedy run per prompt.

**Result.**
- Key-range widening: 1.139 times on average, between 1.119 and 1.161 per prompt. The prediction was above 2 times. The first 10 prompts gave 1.136, and the selection itself predicted about 1.148.
- Exact match, 4-bit keys: 97% in all three layouts.
- Exact match, 2-bit keys: 80% with no swap, 80% moved away, 74% moved in.
- Reversal score: −17 points, with a lower 95% bound of −26 points. The prediction was above +10.
- The "no material reversal" kill check is not applicable, because the widening stayed below 2 times.
- Unquantized model: 99% exact match.

**Checks.** All five sanity tests passed: a planted spike affected only its own block, shuffling within a block changed nothing, the probe matched the repository's cache exactly, the two allocations were 0.0047 gibibytes apart, and the unquantized model scored 99%. The analysis confirmed that the frozen choice was used and that the swap replaced exactly the intended filler slots. The engine's file check passes, and the summary page was rebuilt.

**Caveats.** There is one deterministic run per prompt. The results without a swap were reused from the first run. Graphics-processor use is 7.9 of the 10 hours allowed, including 0.57 hours logged for three jobs that were cancelled before they ran.

_E-0028 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.88 GPU-h (measured). Interpretation happens in S8._
