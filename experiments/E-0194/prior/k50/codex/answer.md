```text
VERDICT: GO — Whether removing the full-precision recent KV window buys enough recurrent precision to improve generated answers at equal runtime memory remains unmeasured; size unknown.

Steps
1. Replay identical texts, varying only the precision of recent KV entries.
2. If prediction loss is negligible, quantize each entry immediately.
3. Spend the released bytes on higher recurrent-state precision throughout decoding.

Closest full texts

Joint KV-Cache and Recurrent-State Quantization (November 2026)
https://arxiv.org/html/2611.38968v1
§6.3: “the state should be the last memory to lose bits at long context, and the KV cache the first.”
Algorithm 1 already implements immediate quantization. Appendix C even compares Qwen3.5-4B KV4/state16 and KV16/state8 at 29.4 MB each, with excess NLL +0.001 versus +0.004. This establishes the allocation direction. It changes the entire cache, leaving the marginal value of protecting recent entries unidentified.

KIVI (February 2024)
https://arxiv.org/html/2402.02750v1
§4.2.1: “This sliding window is crucial to maintaining accuracy for hard generation tasks such as mathematical reasoning.”
Table 3 gives Llama-2-7B GSM8K 5.76 versus 12.74 for all-token asymmetric two-bit quantization versus KIVI-2. Removing protection can be costly. No recurrent state.

SKVQ (May 2024)
https://arxiv.org/html/2405.06219v1
Figure 6: “The result shows that the average score increases as the window size increases.”
Direct window ablation on Mistral LongBench, without a competing recurrent allocation.

Cannot Forget, Cannot Stop (December 2026)
https://arxiv.org/html/2612.29580v1
Table 2 discussion: “Like stochastic rounding, our store matches bf16’s memory footprint and keeps nearly all of its decode throughput”
Its recurrence-specific correction substantially weakens the case for buying FP32.

Run Exact, Rest Compressed (December 2026)
https://arxiv.org/html/2612.07603v1
§4: “Each running request owns exactly one fp32 state.”
StateTier already protects active recurrence, financing it through compressed resting checkpoints and shared memory pooling.

Need and comparison
Hybrid serving operators face a real allocation decision. But using the first paper’s §3 dimensions, a 128-token KV16→4 window releases only 3 MiB on Qwen3.5-4B, versus 24 MiB needed for state16→32, ignoring metadata. Establish feasibility first. Compare against immediate KV4 with stochastic-rounded 16-bit state, selective FP32 slow heads, and protected-window variants at measured equal peak bytes. Require generated accuracy and budget-hit rates alongside replay loss.

File IDs (remaining entries marked listing were assessed from supplied notes only)

arXiv:2611.38968 | part | Steps 2–3 already implemented, no isolated step 1.
arXiv:2402.02750 | part | Recent protection versus all-token quantization.
arXiv:2612.29580 | part | Step 3 selective precision and same-width repair.
arXiv:2612.07603 | part | Step 3 funded by resting checkpoints.
arXiv:2611.12127 | part | Step 3 stochastic rounding restores accuracy without extra bytes.
arXiv:2505.18610v2 | part | Progressive KV precision, no recurrent exchange (listing).
arXiv:2505.18610 | part | Same progressive allocation (listing).
arXiv:2604.12374 | part | Recurrent rounding repair (listing).
arXiv:2611.01864 | part | Recurrent error accumulation theory (listing).
arXiv:2610.15709 | part | Preserves recurrent updates (listing).
arXiv:2610.39931 | part | State allocation and buffered writes (listing).
arXiv:2609.38166 | part | Recent recurrent writes buffered (listing).
arXiv:2608.27513 | part | Decay-based state precision (listing).
arXiv:2609.30950 | part | Fixed-text recurrent loss (listing).
arXiv:2609.38169 | part | Temporal recurrent sensitivity (listing).
arXiv:2609.39185 | part | Same-width state rounding alternative (listing).
arXiv:2610.15139 | part | State precision under matched rate (listing).
NeurIPS2026-LCFM-173810 | part | Same state allocation study (listing).
OpenReview:Ha1JYBbjAn | part | Serial KV loss and scale timing (listing).
arXiv:2607.28495 | part | Fixed-prefix cache comparison (listing).
arXiv:2611.30720 | part | Flush timing changes predictions (listing).
arXiv:2608.28911 | part | KV precision threshold (listing).
arXiv:2610.05685 | part | Reinvests KV savings in token count (listing).
arXiv:2609.02029 | part | KV residency with native recurrence (listing).
arXiv:2612.17776 | different | Joint checkpoint scheduling, no precision exchange (listing).
arXiv:2612.14202 | part | Runtime KV precision policies (listing).
rStation:kv_cache_pareto_frontier/9 | different | Decode cost crossover, no precision exchange (listing).

No selected full text failed to open.
```