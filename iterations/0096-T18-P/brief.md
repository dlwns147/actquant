**What changed.** The pruning-axis gap now has three concrete, competing explanations. After review, the test also checks that a gain really comes from the mask step and not from something else.

**Question.** How do ThinK key-channel pruning and key-cache quantization combine layer by layer, and could that change which configurations win at equal memory?

**Result.** Three hypotheses:
- Pruning also deletes some of the quantization noise on the pruned channels, so at 2-bit keys moderate pruning lowers attention error and the best prune depth should depend on key bits.
- A mask built from query statistics pooled on other documents beats the mask fitted on the last 32 prompt tokens, which would be a cost our J search and the knapsack's tables cannot see.
- The two effects are independent at the tested settings.

One probe on 16 prose documents (about 1–3 GPU-hours) separates them. Our search pick prunes keys to the maximum in 26 of 36 layers at 4.548 GiB, but only in 18 and 9 layers at 5.155 and 5.762 GiB, with few of those at 2-bit keys, so the effect may matter less where the charter's test is.

**Why we think so.** The pipeline order comes from reading the code, and the reviewer's code reading adds details that the test will confirm. The mechanisms are reasoning only. An unaudited repository note shows a sign flip of the rotation-times-pruning effect at deep pruning. No paper found models either effect.

**What would prove it wrong.** Three or fewer of 36 layers show the 2-bit, mask-dependent gain, and the transferred mask is within 3% of the prompt-tail mask.

**Disagreements.** The reviewer wanted a stricter test and a mask that can be built before decoding. We adopted both. We kept one extra ungated comparison as a ceiling.

**Next.** Run the probe, then decide between a bit-conditioned prune rule and transferred-query pricing, each tested on fresh items against the knapsack and grid.

_Written by claude, checked by codex._
