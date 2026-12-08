**What changed.** We identified the missing observation for C-0033 (search seeds select distinct near-ties): whether changing only the seed changes the final compression allocation.

**Question.** At memory targets of 5.155 and 5.762 GiB, do three new Qwen3-8B searches choose different allocations with nearly equal prose-fidelity scores and different benchmark performance?

**Result.** The proposed experiment repeats the original 200-round search with fixed documents and reuses archived scores for exact matches. It locks all picks before comparing performance on the existing eight-family benchmark panel.

**Why we think so.** Historical logs from one search report an average gap of 1.10 macro points for prose-tied configuration pairs versus 1.08 for random pairs. Those figures show that archived allocations can differ. The prediction about new search seeds rests on reasoning only. We do not know yet whether the prediction holds.

**What would prove it wrong.** At either target, three seeds choosing the same allocation, or a benchmark range below 0.4 macro points, would defeat the prediction there. Reproducibly different prose scores would also defeat the near-tie explanation.

**Disagreements.** One model prioritized resampling archived documents and running one new seed. The other prioritized the registered three-seed comparison. Resampling measures document sensitivity, and one new seed gives only a pairwise comparison.

**Next.** Check archived replay, exact score reuse and benchmark costs first. A fully cached CPU check uses zero GPU-hours. Three uncached searches would require roughly 93–144 GPU-hours before benchmarking, above the 64 GPU-hour limit.

_Synthesis by codex, checked by claude._
