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
