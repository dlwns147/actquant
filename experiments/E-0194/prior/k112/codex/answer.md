```text
VERDICT: GO — Whether encoding each waiting write only once improves correct, naturally completed answers under a fixed memory cap when head precision falls remains open. Size unknown. Measure this first.

The proposed steps
1. Round the historical recurrent matrix after every token.
2. Encode each new write once in FP8 and retain eight writes.
3. Account for subsequent state transitions without re-encoding waiting writes.
4. Merge only the oldest write before rounding the matrix.
5. Continue unchanged when a head loses bits during generation.

Closest published work

GGA+PW, October 2026
https://arxiv.org/html/2610.39931
Algorithm 1 implements steps 1, 2 and 4. Appendix B.4 says “existing left factors are re-encoded and their scales updated”. Appendix B.5 says “the window length and the bit width of every head are frozen.” These settle the differences at steps 3 and 5. Section 6 explicitly leaves queue precision insufficiently tested.

DeltaLog, August 2026
https://arxiv.org/html/2608.15533
Section 3.1, Eq. 5 stores update factors and their insertion-time decay, allowing subsequent decay without rewriting them. At merge, “the physical representation contains only the dense base.” It clears the entire log and skips intermediate matrix writes.

LeapQuant, September 2026
https://arxiv.org/html/2609.38166
Figure 2 says “the full state is quantized only once per window”. It preserves recent updates but changes steps 1 and 4.

PACE, October 2026
https://arxiv.org/html/2610.29545
Section 5.1 describes “holding the tokens generated since the last rounding in the decode buffer”. Table 3a raises INT4 accuracy from 76.7 to 84.1 at period eight, increasing resident bits from 4.60 to 5.28. It changes the rounding schedule.

ReplaySSM, October 2026
https://arxiv.org/html/2610.13778
Section 3 says a flush “writes the new checkpoint to HBM, and clears the buffer.” It retains inputs for replay but merges them together.

File IDs (* = local listing or notes only)

2610.39931 | part | Re-encodes waiting left factors and freezes widths.
2609.38166 | part | Quantizes at window boundaries.
2610.15709 | part | Low-rank bypass merges every m steps.
2610.29545 | part | Periodic matrix rounding.
2610.13778 | part | Flushes the whole input buffer.
2611.38968 | part | Joint precision grid and error feedback, no rolling write queue.
2609.38169* | part | Allocates recurrent precision without protected writes.
2609.30950* | part | Weights recurrent rounding errors without delayed writes.
2608.27513* | part | Decay-based mixed precision without a rolling queue.
2612.02307* | different | Adaptive residual uses a shared value basis.
2611.14246* | different | SVD compresses accumulated state.
2611.36893* | part | Compresses changes between checkpoints.
2612.14411* | part | Logs transitions for branching and replay.
2608.30310* | different | Replays a suffix for prefix caching.
2612.07603* | different | Compresses inactive states.
2505.18610* | part | Shrinks KV precision during generation.
2402.02750* | part | Protects recent KV entries.
2608.23599* | part | Freezes precision after KV window exit.
2612.22714* | part | Quantizes the oldest complete KV page.
2612.18060* | part | Changes KV precision under memory pressure.
https://veloxquant.dev/docs/algorithms/age-tiered* | different | Reassigns precision by age.
https://github.com/HallerPatrick/StateQuant | part | Implements published GGA+PW.
https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md | part | Documents Algorithm 1 and FP8 queue storage.

Need and strongest comparison

Hybrid-model serving engineers already have StateQuant’s GGA+PW implementation. GGA+PW Table 1 reports Qwen3.5-4B macro accuracy rising from 50.92 to 69.83 with PW-S8. That measures adding the window. The incremental benefit of immutable writes remains unknown.

Compare published PW-S8 against immutable writes with identical transitions, widths and measured peak bytes, separately under fixed and falling widths. Charge any extra transition records. Report natural completion, correctness and latency. Since every proposed arm already uses PW, explicitly vary queue maintenance to isolate the contribution.

All five cited full texts opened.
```