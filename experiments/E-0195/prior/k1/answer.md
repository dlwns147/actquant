# Codex: GO
```
VERDICT: GO — How much delayed KV demotion improves uninterrupted Qwen3.5-4B generation over identical final widths from token zero remains unmeasured (size unknown). The leading explanation for the restart advantage is already published.

Steps
1. Reserve a fixed runtime budget for recurrent state and growing KV.
2. Begin at KV4 and demote existing KV only upon filling memory.
3. Compare against the same final widths throughout uninterrupted generation.
4. Attribute excess completion after restarting identical prefixes to reconstructed state, KV, or other execution differences.

Closest full texts

PM-KVQ, July 2026 revision
https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”
Direct precedent for steps 1–2, including 4→2. Appendix C.8 explains early precision benefits. Table 4 compares shrinking arithmetic. Neither isolates the requested hybrid restart interaction.

Cannot Forget, Cannot Stop, December 2026
https://arxiv.org/pdf/2612.29580
§4.5: “Because prefill rounds the state far less often than autoregressive decoding, each rebuild erases most accumulated rounding error.”
Table 3 directly intervenes on rebuild frequency. Qwen3.5-9B bf16 excess budget hits fall from 37.9 points uninterrupted to 8.5 at 16K rebuilds and 1.9 at 4K. Table 11 finds −1.59 nats at the 4B thinking closure under bf16. Strong causal precedent for step 4. The KV schedule interaction remains open.

Stage-Replay Divergence, July 2026
https://arxiv.org/pdf/2607.28495
Table 4: “Suffix different 166/200 0/200”
BF16 versus FP32, identical prefixes, incremental versus fresh prefill. Establishes a competing KV explanation for step 4 on a nonhybrid model.

Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/pdf/2611.38968
Table 1: “Joint KV4 + S6, EF 32 +0.044 0.555 1.00”
Same 4B model and joint allocation, fixed widths. Memory accounting at 512 tokens leaves the live growing-budget decision unresolved.

Downshift, December 2026
https://arxiv.org/pdf/2612.18060
Appendix B: “we keep only the requests that completed in both runs.”
Live pressure-triggered precision demotion. Its paired accuracy comparison cannot settle differential completion.

File IDs (listing only except the five full texts above and their version aliases)

arXiv:2505.18610 | part | 2, progressive shrinking
arXiv:2505.18610v2 | part | 2, same revised method
arXiv:2612.29580 | part | 4, causal rebuild experiment
arXiv:2611.12127 | part | 4, recurrent rounding and length
arXiv:2607.28495 | part | 4, identical-prefix KV reconstruction
arXiv:2611.38968 | part | 1, joint static quantization
arXiv:2612.18060 | part | 2, pressure-triggered demotion
arXiv:2603.08727 | part | 2, capped demotion and eviction
arXiv:2611.29497 | part | 2, constant-budget online actions
arXiv:2609.07966 | different | 2, admission-time choice
arXiv:2612.14202 | part | 2, mixed-precision runtime
arXiv:2609.33536 | part | 2, mixed-fidelity execution
arXiv:2610.05685 | part | 3, equal-byte static tradeoffs
arXiv:2510.01290 | part | 3, adaptive precision and length inflation
arXiv:2608.04771 | part | 3, compression-dependent output length
arXiv:2606.03458 | part | 3, cumulative KV errors
arXiv:2605.23200 | different | 2, retained-position allocation
arXiv:2402.02750 | part | 2, delayed residual quantization
arXiv:2610.24499 | different | 2, delayed prefill eviction
arXiv:2610.19605 | part | 2, mixed-precision long decoding
arXiv:2609.04748 | part | 4, cache-dependent trajectories
arXiv:2611.30720 | part | 4, historical restoration changes logits
arXiv:2608.30310 | part | 4, recurrent reconstruction with retained KV
arXiv:2609.33477 | part | 4, suffix replay
arXiv:2609.04434 | part | 4, selective hybrid memory retention
2026.findings-emnlp.2061 | part | 4, same selective retention
arXiv:2612.07603 | part | 4, running versus resting precision
arXiv:2612.14411 | part | 4, branched recurrent checkpoints
arXiv:2609.36526 | part | 4, counterfactual continuation
arXiv:2611.40077 | part | 4, decay controls reasoning duration
sglang#51531 | part | 4, recurrent dtype and cutoffs
arXiv:2610.15139 | part | 4, recurrent quantization feedback
NeurIPS2026-LCFM-173810 | part | 4, same feedback mechanism
arXiv:2609.38169 | part | 4, recurrent error propagation
arXiv:2609.04490 | part | 4, recurrent write-back
arXiv:2609.39185 | part | 4, recurrent rounding mitigation
arXiv:2608.27513 | part | 1, decay-aware state allocation
arXiv:2610.39931 | part | 1, low-bit GDN allocation
arXiv:2609.30950 | part | 1, recurrent storage distortion
arXiv:2612.11997 | part | 4, compression-induced nontermination
arXiv:2611.37751 | different | 4, expert-weight termination repair
arXiv:2606.25519 | different | 4, weight-induced length inflation
arXiv:2606.00206 | different | 4, hesitation-marker intervention
arXiv:2605.05561 | different | 4, external stopping controller
liquid-antidoom-2026-07 | different | 4, unquantized repetition
rStation:kv_cache_pareto_frontier/1 | part | 1, same-model KV2/KV4 allocation
rStation:kv_cache_pareto_frontier/9 | part | 1, recurrent memory crossover

Need and decisive comparison

Serving operators already encounter this confound through vLLM preemption. Table 6 of Cannot Forget reports Qwen3.5-4B budget hits of 70.9% with bf16 versus 52.3% with same-width stochastic rounding.

Compare uninterrupted PM-KVQ-style demotion against uninterrupted fixed widths at matched measured peak bytes, with stochastic rounding as a strong state baseline. Cross both schedules with identical-prefix rebuilds, then swap recurrent state and KV separately. Report paired completion and correctness over every prompt. The difference between schedule gains with and without rebuilds is the first missing measurement.

All five selected PDFs opened.
```

# Claude: GO
I've finished reading and searching; here is the verdict.

```
VERDICT: GO
What is left: nobody has measured how much "drop KV from 4 bit only when the
fixed memory is full" gains over the same widths from token 0 on a hybrid
model, once no text is restarted at the cut. Nobody has explained why a text
continued from a cut finishes more often either. Size unknown; this is the
first measurement.

Closest works
- PM-KVQ, arXiv:2505.18610v2 (ICLR 2026; v2 2026-07). It is the method:
  "initially store the KV Cache in 16-bit ... Once the memory budget is fully
  utilized ... progressively reducing the bit-width" (§3.1). Shrinking "is
  triggered only when memory is fully utilized" (§4.3). Where it differs (the
  benefit): the ablation (§4.4.1, Table 4) compares only shift variants. The
  claim against Fbit-from-start is qualitative, with no table (App. C.8).
  Baselines are KIVI cut off at the budget (C.3). No restart at the cut, no
  finish rate, no hybrid.
- ARKV, arXiv:2603.08727 (2026-03). Tailoring "triggered when the KV cache
  reaches the limit" (§IV-F). Its quant-only baseline is FP8 from the start
  with memory not matched (§V-C). No length or termination data (§V-G).
- Gossamer, arXiv:2611.29497 (2026-11). "When the main cache budget is
  exceeded, the DAU engine activates" (§IV-E). Never compares with
  quantizing from token 0. No cap or truncation rates. Last ~20k chars not
  read.
- Downshift, arXiv:2612.18060 (abstract page only). Drops bits of running
  requests under pressure (INT8 to INT4 or 2-bit). Reports SLO misses, not
  accuracy against low bits from the start.
- LoopGuard, arXiv:2604.10044 (§1, §3.3). "KV cache reuse preserves and
  reinforces the same trajectory." This is a candidate reason a restarted
  text escapes loops. It has no cached-vs-recomputed experiment.

Ids from the files
2505.18610 / v2 PM-KVQ: part (lowering trigger; benefit never isolated)
2603.08727 ARKV: part (trigger; no from-start control)
2611.29497 Gossamer: part (trigger; no control, no finish rate)
2612.18060 Downshift: part (mid-decode drop; no quality control)
2609.33536 ElasticKV: part (fidelity under pressure; no long-output accuracy)
2608.23599 Geodesia-KV: part (one-way demotion; PPL only)
2609.07966 MetaKV: different (one choice at admission, no reselection)
2604.10044 LoopGuard: part (why-finish step; untested)
2609.04748 Same Request: part (cache vs recompute changes paths; no finish rate)
2611.12127 Lost in Rounding: part (length effect; arms differ from token 0)
sglang#51531: part (cut-offs per 1,000 rise; bf16 state, not KV cuts)
2611.38968 joint KV+state: different (uniform widths from the start)
2612.11997 Compression breaks CoT: part (non-termination; weights only)
2608.30310 Tail-Replay: different (prefix replay for reuse, not a cut)
2611.30720 flush-then-crop: part (maintenance changes logits; no task score)
2610.20641 AbridgeKV: different (trained; truncation reported)
2605.05561 BitCal-TTS / 2606.25519: different (stopping under 4-bit weights)
2412.12706 More Tokens, Lower Precision: different (static; seen in a search listing only)

Is the need real?
Yes. PM-KVQ, ARKV, Gossamer and Downshift all ship "lower only when full".
Today people adopt it on the qualitative claim alone. The from-start
control, the effect of restarting at the cut and the finish rate are absent
from every paper I opened.

Strongest method to compare with
PM-KVQ's Equivalent Right Shift, with first and last 128 tokens kept at
16 bit. Run it at matched packed peak against the same widths from token 0,
with continuous decoding through the cut (no restart). Report finish and
cap rates next to accuracy.

Unopened or partly seen: ARKV and LoopGuard PDFs did not decode, so I read
their HTML versions. Downshift: abstract page only. Gossamer: last ~20k
characters not read.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [ARKV](https://arxiv.org/html/2603.08727) · [Gossamer](https://arxiv.org/html/2611.29497) · [Downshift](https://arxiv.org/abs/2612.18060) · [LoopGuard](https://arxiv.org/html/2604.10044) · [More Tokens, Lower Precision](https://arxiv.org/html/2412.12706v1)

