## K1: Length-conditioned per-request KV precision

**The case against it**

1. **The wrong rival.** The candidate's comparator is a static KIVI allocation sized for the worst-case length. The strongest published method for this exact problem is PM-KVQ (arXiv:2505.18610, ICLR 2026). It keeps the memory budget fixed and lowers KV bit-width step by step within each block as the cache fills. That already gives short requests high precision and long requests low precision, with no predictor and no fallback. The CHARTER names it as the comparator for this axis (§2a, user 15:40, "pmqkv"). PI-6, which extended PM-KVQ to weights, was gated and rejected (commit 8a02465). Testing K1 against static KIVI tests a rival nobody would deploy. Pattern: `strawman-rival`.

2. **Prediction adds nothing over PM-KVQ when each request has its own memory cap.** This can be worked out now; no data is needed.
   - Take a request whose actual length is L. Under the progressive schedule it ends at roughly b(L), the bit-width at which L tokens fill the cap. That is the same bit-width a perfect predictor would choose.
   - The only cost of the progressive schedule is rounding the early tokens a second time.
   - Its advantage is that every token decoded before the cache fills runs at higher precision. The prediction rule instead runs a request predicted to be long at low precision from the first token.
   - So even a perfect predictor at best ties PM-KVQ, apart from the re-rounding error. A real predictor, with errors and mid-run fallbacks, does worse.
   - Knowing the length ahead of time only matters when many requests share one memory pool (admission control, scheduling). That is a serving-systems question. Fuel Gauge (arXiv:2603.10335) already predicts chain-of-thought length to allocate KV memory. It is also peripheral to this charter, which is about allocation search metrics and methods.

3. **The "precision makes generation longer" effect is already known.** Our own E-0064 and E-0066, arXiv:2611.12127, "Quantization Hurts Reasoning?" (arXiv:2504.04823: aggressive low-bit quantization lengthens outputs) and ThinKV (arXiv:2510.01290: quantization inflates generation length) all report it. The secondary test, showing a precision-blind predictor loses half the gain, would confirm an effect already reported.
   - Against PM-KVQ the effect does no harm: the schedule reacts to the length that actually happens, so it never mispredicts.
   - The effect is therefore an argument for the progressive schedule, not for prediction.

4. **The loss branch is already known too.** If K1 loses, the conclusion "static worst-case sizing is right" is false: PM-KVQ already beats static sizing at the same memory (up to +8% in its paper). The question is set up so that neither outcome teaches anything new about the method that matters.

5. **Lane and thesis fit.** This is dense Qwen3-8B work, while the CHARTER's main topic is hybrid models (T-4). The link to T-3 ("length reorders allocations") is in words only: no allocation ranking is tested across lengths.

**One-sentence contribution if it wins (against the stated comparator):** "Choosing KV bits per request from a predicted length beats static worst-case KIVI." A reviewer would answer that PM-KVQ already does this without a predictor. Against PM-KVQ, the argument in point 2 says it cannot win by more than the re-rounding error. That makes it incremental at best.

**Can the test decide?** On the comparison as written, yes, but it decides the wrong question. On the right comparison the answer follows from the reasoning above. Something new would need a shared memory pool across a batch, a different objective (throughput or admission), and therefore a systems paper. That is out of scope.

**Sources:**
- [PM-KVQ (arXiv:2505.18610)](https://arxiv.org/abs/2505.18610v1), [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html)
- [Fuel Gauge (arXiv:2603.10335)](https://arxiv.org/pdf/2603.10335)
- [ThinKV (arXiv:2510.01290)](https://arxiv.org/html/2510.01290v1)
- [Quantization Hurts Reasoning? (arXiv:2504.04823)](https://arxiv.org/html/2504.04823v2)

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "strawman-rival", parent: "PI-6 (PM-KVQ extension, rejected; commit 8a02465)", nearest: "PM-KVQ arXiv:2505.18610 (progressive in-block bit reduction at fixed memory budget); Fuel Gauge arXiv:2603.10335 (CoT-length prediction for predictive KV allocation); ThinKV arXiv:2510.01290 and arXiv:2504.04823 (quantization lengthens generation); internal E-0064 / E-0066, arXiv:2611.12127", reason: "Comparator is static worst-case KIVI, not PM-KVQ, which already gives short requests high precision and long ones low at fixed memory with no predictor. Worked out now: under a per-request cap the progressive schedule ends at the same bits b(L) as a perfect predictor and runs earlier tokens at higher precision, so prediction at best ties it apart from re-rounding error; mispredictions and fallbacks only lose. The precision-length feedback is already reported (E-0064/E-0066, 2504.04823, ThinKV) and harms prediction, not the progressive schedule. The loss branch ('static sizing is right') is already false per PM-KVQ. Length prediction pays only with a shared batch memory pool (admission/scheduling), a systems question outside the charter that Fuel Gauge already covers.", contribution: "Per-request KV bits chosen from a predicted output length beat static worst-case KIVI at equal per-request memory; a predictor-free progressive schedule (PM-KVQ) already achieves this and by derivation at least ties a perfect predictor."}
```
