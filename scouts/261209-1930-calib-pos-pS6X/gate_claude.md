The batch has one candidate, K2. I reject it and rate it incremental. Its causal core is already being tested in the parent experiment. The new pieces either can't tell the rival accounts apart or are compared against a weak baseline.

## K2: Write-through of recurrent-state error into attention KV rows

**Parent already tests the mechanism.**
- C-0154 ("Hybrid upstream state error lives as long as the attention KV it corrupts", hypothesized) is the parent. E-0069 was its feasibility check (done), and E-0070 (reviewed, locked, running) is its test.
- E-0069 found that swapping only the KV rows written during the perturbation removes 0.66 [0.57, 0.76] of the post-release tail. The reciprocal swap carries 0.56. Layers 1-2 and 20 leave no tail.
- E-0070 extends this to 5.4K post-release steps on an effective-median clock.
- K2's clean-KV recompute arm and its "≥60% removed" prediction therefore re-measure a number we already have (0.66).
- K2 adds two things: the gold record placed inside vs outside the quantized window, and a read-weighted state allocator.

**The inside/outside ratio uses a rival that doesn't exist (strawman).**
- Neither cited paper predicts "inside ≈ outside" for answer NLL.
- When the gold record is read in while the layer-0 state is wrong, its hidden states are corrupted in every layer above layer 0. That includes the GDN layers' own states, not just the attention KV. So every account predicts inside > outside.
- 2611.38968 says this itself (HTML, read 2026-12-09):
  - "attention layers read hidden states that were produced by GDN layers carrying" state error;
  - "Retrieval reads the needle back through attention over the cached keys … it is the fidelity of the KV cache … that decides."
- So a ratio ≥3 does not separate the KV-write-through account from the decay or independence accounts. Only the row-swap does that, and E-0069/E-0070 already run it.
- The ratio is also numerically fragile. E-0069's whole tail is +0.0153 nats (lower 95% bound +0.008). With the gold record outside the window, the excess NLL is near zero, so the ratio's denominator is near zero and its paired CI can't be pinned down. "Kill at ≤1.5" is not attainable as a clean result.

**The allocator follow-up can't be built as stated and has a weak comparator.**
- "Downstream reads of the rows each layer's state wrote" depend on the query, which arrives after the state has already been quantized. In practice it would have to be a calibration-time average. That is a length-specific per-layer weight, i.e. GGA calibrated at the deployment length.
- The honest comparator is therefore GGA calibrated at 32K, not GGA calibrated at 4K. Beating GGA@4K only shows that calibration length matters, which 2611.38968 already says ("a single quantization policy cannot be optimal across context lengths").
- Sensitivity is concentrated in layer 0: 80% on 4B in 2611.38968, and E-0069 finds layer 0 the only layer with a tail. With that, the read-weighted rule reduces to "give layer 0 more bits", which GGA already prices.
- The wrong-record endpoint is event-limited at state INT4. E-0047 saw 5 excess wrong records out of 200. G-0164 and G-0169 show 4-bit state errors mostly produce malformed answers, not wrong records. A 1K-token window at a single layer will give even fewer events.

**Contribution if it wins:** "an early-layer state error hurts most when the needle's KV rows were written while it was live." That is the parent's mechanism restated for one position stratum. A main-venue reviewer would call it incremental.

**If it loses:** C-0154/E-0070 still settle the causal path. Nothing changes.

```gate
gate:
- {id: "K2", verdict: REJECT, class: incremental, pattern: "split; strawman-rival; remeasure", parent: "C-0154 (hypothesized) / E-0070 (running, locked; E-0069 feasibility done)", missing: "", searched: "2026-12-09; 'hybrid linear attention recurrent state quantization error propagates into attention KV cache first layer sensitivity'; arXiv:2611.38968 HTML read; internal grep E-0069/E-0070/C-0154/G-0164/G-0169/E-0047", nearest: "arXiv:2611.38968 (layer 0 = 38%/80% of summed single-layer effect; 'decay half-life does not order the layers'; 'attention layers read hidden states produced by GDN layers carrying' state error; 'two memories can be allocated almost independently'; 'a single quantization policy cannot be optimal across context lengths'); E-0069 done (KV-only swap removes 0.66 [0.57,0.76], reciprocal 0.56); E-0070 running (same swap at 5.4K post-release steps); G-0164/G-0169 (4-bit state -> malformed, not wrong records)", shown: "E-0069 already shows ~2/3 of the layer-0 tail lives in KV rows written while the error was live; 2611.38968 already places the error path through hidden states feeding attention and says the best policy depends on length", open: "Only whether the KV-borne share grows with downstream reads of those rows. The inside/outside contrast cannot test this, because every account predicts inside > outside. The parent's row-swap restricted to gold-record rows could test it, as an optional E-0070 analysis.", reason: "Clean-KV recompute (>=60%) re-measures E-0069's 0.66. The rival's 'inside ≈ outside' prediction is not made by any cited paper, because the gold record's own hidden states are corrupted whatever the path. With E-0069's tail at +0.015 nats, the ratio's denominator is ~0 and the ratio is unstable. The read-weighted allocator would need query reads before they happen, so it reduces to a length-calibrated per-layer weight. It is tested against GGA@4K instead of GGA@deployment-length (weak comparator), on a wrong-record endpoint that is event-limited at state INT4 (E-0047: 5/200).", contribution: "If it wins: early-layer state error hurts most when the needle's KV rows were written while it was live. That is a position stratum of C-0154's write-through mechanism, so it is incremental."}
```

Sources:
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv:2611.38968)](https://arxiv.org/html/2611.38968)
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv:2609.30950)](https://arxiv.org/pdf/2609.30950)
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/pdf/2609.38169)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv:2611.01864)](https://arxiv.org/pdf/2611.01864)
- [Scale-state feedback (arXiv:2610.15139)](https://arxiv.org/pdf/2610.15139)
