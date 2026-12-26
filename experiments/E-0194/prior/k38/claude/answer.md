```
VERDICT: STOP
The core of this method is already published. PM-KVQ stores the KV cache at higher precision, then shrinks the bit width when memory is full, so the cache ends at an allocated final width. What is left would not change what the person does.

Closest works
- PM-KVQ, arXiv 2505.18610 (May 2025; v2 July 2026; full HTML opened). §3.1 says "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy", going "16, 8, 4, and 2 bits". The final widths per transformer block come from an integer program (§3.2). The first and most recent 128 tokens are kept at INT16 (§4.1.2). §C.8: "the first 16K tokens are generated using a higher-precision KV cache".
  - Shares: start wide, requantize under a cap, finish at the static plan's widths, protected prefix.
  - Differs: it starts at 16 bit, not 3. It does not say whether the oldest tokens are shrunk first. It has no ablation of progressive versus static at the same final widths (v2: Tables 4, 7 and 12 do not isolate it). The plan's 3-bit start spends less of the early slack, so on paper it is weaker than PM-KVQ.
- BreadthKV, arXiv 2610.05685 (Oct 2026; HTML opened). Tokens drop from fp16 to b bit as they age, but "b is fixed for the whole run". §5.2: "No single bit-width is best everywhere". It cites PM-KVQ for lowering precision over time and does not test that itself.
- Downshift, arXiv 2612.18060 (Dec 2026). Seen only on the file note and a secondary summary page; the arXiv page was not opened. It lowers the KV precision of requests already running, under memory pressure, by dropping low-order bits of a nested INT8 code.
- RateQuant, arXiv 2605.06675. Seen in a search snippet only. It lists recency-aware bits ("more bits to recent tokens") as future work.
- Listing only: ThinKV 2510.01290. Would not open (binary PDF): CoMiX KV 2611.10096.

Ids from the files
- 2505.18610 / 2505.18610v2 PM-KVQ: same. Decided by the shrink-when-full step.
- 2612.18060 Downshift: part. Requantizes under pressure, but per request and for latency.
- 2611.29497 Gossamer: part. Chooses quantization when the cap is exceeded, alongside eviction.
- 2603.08727 ARKV: part. Demotes to FP8 under a cap, by importance, not age.
- 2609.33536 ElasticKV: part. Changes fidelity under memory pressure.
- 2609.07966 MetaKV: different. Picks one configuration at admission.
- 2402.02750 KIVI: part. Age split (recent fp16), one fixed width.
- 2610.11245 READKV: different. The stored code is fixed; only what is read changes.
- 2511.18643 Kitty: part. Supports the protected first 32 tokens.
- 2508.04257 KVSink, 2403.01241 IntactKV: part. The protected-prefix step only.
- rStation/1, rStation/8, 2607.16184 PagedWeight, 2026.findings-acl.201 HqeKV: different. Static or per-page allocation.

Is the need real?
Yes. PM-KVQ (long chain-of-thought under a memory budget) and Downshift (serving under pressure) both meet it today by writing wide and shrinking when memory runs out.

What is still unmeasured
Nobody has measured the isolated gain over the static plan at equal memory. The size is unknown: the PM-KVQ 2-bit, batch-40 gap (40.00 vs 32.08 AIME-24 against KIVI, Table 2) mixes three components. The gain also shrinks as outputs get longer, because only the tokens read before the cap fills benefit (§C.8). That is a measurement of a published method, not a new one, so it does not meet the "novel" goal.

Baseline any plan must beat
PM-KVQ's progressive shrink (Equivalent Right Shift, 16→8→4→2 bits, sink and recent window at INT16). A plan must also beat the static plan with its slack filled at the highest width that fits.
```

Sources:
- [PM-KVQ](https://arxiv.org/html/2505.18610), [v2](https://arxiv.org/html/2505.18610v2)
- [BreadthKV](https://arxiv.org/html/2610.05685)
- [Downshift summary](https://welcome.ai/content/downshift-adaptive-memory-management-for-reliable-llm-serving)
- [RateQuant](https://arxiv.org/html/2605.06675)
- [ThinKV](https://arxiv.org/html/2510.01290)
- [CoMiX KV](https://arxiv.org/pdf/2611.10096)
- [ARKV](https://arxiv.org/html/2603.08727v1)
