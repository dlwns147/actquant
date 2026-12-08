**What changed.** Nothing about the science yet. The redundancy test is redesigned so that its two compressed models can actually be built within the memory budget.

**Question.** When the correct record appears twice in a 16K-token prompt instead of once, does the ranking of a cache-compressed versus a weight-compressed Qwen3-8B (equal memory) flip?

**Result.** The old design started from 3-bit weights, which already exceed the 5.155 GiB cap. The new design starts from 2-bit weights and raises some layers to 3 bits. If a 30-item pilot shows either model answering fewer than 15% or more than 85% of single-copy questions, it switches to 3/4-bit weights at the 5.762 GiB budget. The bit maps and memory bytes are saved before any decoding.

**Why we think so.** The memory arithmetic comes from the executor's own numbers, which were not saved. I could not rerun the memory calculator, so a CPU check of it is the first step of the run. The science is reasoning only.

**What would prove it wrong.** An interval for the change in the cache-versus-weight gap that sits inside plus or minus 5 points, which would drop the idea. At 400 items this may stay unresolved.

**Disagreements.** None. This is a single-model stage and the other model reviews it at this gate.

**Next.** Queue it: about 7.5 GPU-hours, hard cap 10. Either outcome changes our next step (open a mechanism ticket or stop the thread). We do not know yet whether 2/3-bit weights can do this task.

_Written by claude (owner, no review this stage)._
