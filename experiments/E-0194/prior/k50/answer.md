# Codex: GO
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

# Claude: STOP
```
VERDICT: STOP
The core is already published. Low-bit KV cache papers have measured how much it costs to quantize
the newest entries. They found little loss at 4–8 bits, where FP8 from token 0 is standard serving
practice, and large loss at 2 bits or heavy compression, where everyone keeps a 32–128 token window.
Serving hybrid models already keeps the recurrent state in FP32 by default. A fixed-text test would
only measure what these sources report. The freed memory is a constant R tokens × attention layers,
far smaller than the state.

Closest works (full text opened unless marked)
- kvtc, arXiv:2511.01815 (2025-11), App. B.7, Table 13: "increasing the length of sliding window
  improves downstream performance". Llama-3.1-8B at 64×, window 1 vs 128: GSM8K 41.2 vs 56.8,
  LITM 68.3 vs 99.4, RULER-VT 87.7 vs 99.8. This is our test step, measured on generated
  answers, not fixed texts. It differs in being dense-model only, with no transfer to state.
- KIVI, arXiv:2402.02750 (2024-02), §3.3: the window "is crucial for obtaining desirable
  performance on hard tasks, such as GSM8K". Table 5 (2-bit, R 32–128): GSM8K 19.86–20.77,
  "no consistent pattern". It has no R=0 arm.
- InnerQ, arXiv:2602.23200 (2026-02), §6.1/Fig. 5: "even a modest high-precision window of size 32
  yields a substantial accuracy improvement", and the effect "is highly dependent on both the model
  and the task". w_recent=0 is not tested.
- MixKVQ, arXiv:2512.19206, §4.2/App. E: it keeps an R buffer as a "temporal stabilization window".
  R 32–256 gives perplexity 7.03–7.09.
- vLLM docs, seen only in search listings: the default SSM cache dtype is float32. The FP8 KV cache
  quantizes every token, and a skip-layers option exists for hybrids.

On-file ids
- 2402.02750 KIVI | same | test step
- 2603.08727 ARKV | part | recent window protected, decision step
- rStation/1 | part | BF16 tail retained
- 2611.29497 Gossamer | part | 75/25 FP/quantized split
- 2505.18610 PM-KVQ | part | window plus progressive bits
- 2511.18643 Kitty | part | sink/window tokens kept FP16
- 2611.10096 | part | recent window is the assumption
- 2611.38968 Joint KV+state | part | reallocation step, uniform widths
- 2610.39931 GGA+PW | part | state-side window, the exchange is left open
- 2609.38166 LeapQuant | part | recent state writes buffered
- 2610.29545 PACE | part | state buffer
- 2611.12127 Lost in Rounding | part | value of high-precision state
- 2604.12374 Nemotron 3 Super | part | stochastic rounding (SR) at the same width fixes FP16 state
- 2612.29580 | part | FP32 on the slowest 10% of heads
- 2510.10964 Not All Bits | different | dense models, eviction vs quantization

Is the need real? Partly. Teams serving hybrids on memory caps do face it. Today they run FP8 KV
from token 0, or 2–4-bit KV with a 128-token window, plus an FP32 state. Where state width is
squeezed, they use stochastic rounding or FP32 on selected heads (2604.12374, 2612.29580). Nobody
publishes the window-bytes-for-state-bits exchange because the window's bytes are a small,
length-independent constant. The cheaper move is to put more state precision on the heads that
need it.

Strongest comparator: at equal packed peak memory, KIVI-style K2–4 with a 128-token window plus
GGA+PW state (2610.39931), or FP8-from-start KV plus an FP32 state.

Not opened: the MixKVQ PDF did not decode, but the HTML did. kvtc App. B.15 was not reached.
Nemotron and the vLLM docs come from search listings only.
```

Sources: [kvtc](https://arxiv.org/html/2511.01815) · [KIVI](https://arxiv.org/html/2402.02750v2) · [InnerQ](https://arxiv.org/html/2602.23200) · [MixKVQ](https://arxiv.org/html/2512.19206) · [SKVQ](https://arxiv.org/html/2405.06219v3) · [vLLM model config docs](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/config/) · [vLLM FP8 KV blog](https://vllm.ai/blog/fp8-kvcache)

