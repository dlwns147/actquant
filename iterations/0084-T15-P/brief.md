**What changed.** The reviewer showed that our first design for the shared key-scale question was confounded, so the test now changes only which keys share a quantization block and asks about complete answers.

**Question.** Can an irrelevant span that shares a key-cache quantization scale with the evidence flip which of two memory-matched compression allocations answers a lookup better?

**Result.** Key quantization uses one range per channel for each block of consecutive tokens, so one extreme token coarsens every key in its block, and allocations with fewer key bits should suffer more. The new test keeps each prompt unchanged and only moves an extreme-range span into or out of the answer's block. It compares a 2-bit-key and a 4-bit-key allocation at 5.762 GiB on up to 100 fresh synthetic lookup prompts. A separate CPU census of stored outputs counts wrong-record splices and cap hits that had already answered correctly.

**Why we think so.** The block-sharing arithmetic and the outlier-token effect are reported in verified papers. That the effect reverses an allocation ordering is reasoning only, and my prior is about 20%.

**What would prove it wrong.** With the keys' range verified to rise at least twofold, the reversal being below 10 percentage points on one side, or the same allocation winning in both layouts.

**Disagreements.** None open; the reviewer's fixes were adopted, and I kept its 10-point margin.

**Next.** Run the screen (at most 10 GPU-hours on L40S) and the census (no GPU), then analyze. If it reverses, replicate on three pairs.

_Written by claude, checked by codex._
