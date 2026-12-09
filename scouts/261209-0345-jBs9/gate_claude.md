K2 should be rejected: the question is incremental, and the one new part it would add is a per-head setting choice.

**What it asks.** Choose round-to-nearest (RTN), stochastic rounding (SR) or error feedback (EF) separately for each head and bit width of the recurrent state. The choice would come from a ratio κ: the error RTN builds up by dropping updates smaller than half a step, divided by the noise SR adds over the head's memory length.

**The case against it**

1. **The mechanism is already published.**
   - 2609.39185 (the low-discrepancy dither paper) says RTN "discards small updates, so its error keeps growing", and that "a discrepancy analysis explains this ordering" of RTN, SR and dither.
   - Dropped small updates versus SR noise is also the textbook stagnation-versus-variance trade-off from the stochastic rounding literature.
   - So κ restates a known explanation as a per-head formula. It predicts nothing that this account plus bit width does not already predict, except that heads differ.

2. **The strongest rival is missing.** 2611.12127 already picks heads for SR: "SR on 25% of heads (an intermediate-decay band) removes the effect, while random heads and the top teacher-forced-KL octiles do not." κ grows with memory length, which is set mostly by decay, so a decay-band rule is the obvious rival. The design never tests it.
   - The rivals it does list ("SR everywhere", "RTN+EF everywhere") are uniform rules, which a mixed rule beats almost by construction (`strawman-rival`).
   - The same abstract says that in Qwen3.5 "the effect is spread across heads". That works against the per-head spread the candidate needs on our model family.

3. **The papers do not really conflict.** At bf16 the rounding step is relative to each value's size and the effective precision is high. At INT4 it is a fixed step with large SR noise. 2610.15139 already puts the crossover near INT6–8. So the bit-width part is already answered. The only new prediction is that crossover points differ across heads by more than 1 bit. That is a stratum of a published question (`split`), and acting on it means setting a per-head mode (`knob`).

4. **The design cannot decide as written.**
   - Its own hypothesis says most heads cross over between INT6 and INT8. At 6 bits, then, κ assigns almost every head to RTN, and the mixed rule differs from uniform RTN on only a few heads. A gain of 0.01 nats or more is unlikely to come from those heads alone.
   - The bytes cannot be matched as described. RTN+EF with a 4-bit residual stores about 10 bits per entry, against 6 for RTN or SR. Matching it means 2-bit RTN plus a 4-bit residual, which is a different quantizer, and the outcome then depends on how bytes are counted.
   - The kill branch says "adopt the winning uniform mode". A plain sweep of the uniform modes gives that answer without κ, so a loss changes nothing (`cannot-fail`).

5. **Internal precedent.** In E-0050 (G-0165), an allocation built from a mechanism-derived per-head score lost to the gradient-weighted allocation (GGA). The candidate already concedes this, which is why κ uses the size of dropped updates rather than their count. κ has the same weakness here: nothing shows it would beat a decay-only or gradient-weighted rule.

**If it wins:** "A per-head rounding mode chosen by κ beats uniform modes on Qwen3.5." A main-venue reviewer would call that a per-head setting on top of a known mechanism, applied by 2611.12127 through decay bands. **If it loses:** we adopt a uniform mode, which the stack decision needs anyway.

**What to keep.** The useful part is choosing which uniform state quantizer (RTN, SR, RTN+EF or dither) our hybrid stack uses, at honestly matched bytes. That is the per-component quantizer choice the user asked for (charter §2a), and it belongs with E-0054's baseline reproduction, not as a claim. It could come back as a claim only if it predicts something the decay-band rule does not, such as heads in the same decay band that need opposite rounding modes, and is tested against that rule.

```gate
gate:
- {id: "K2", verdict: REJECT, class: incremental, pattern: "split; strawman-rival; knob", parent: "", nearest: "arXiv:2611.12127 (SR on 25% intermediate-decay heads removes the effect; Qwen3.5 effect spread across heads); arXiv:2609.39185 (RTN discards small updates, discrepancy analysis explains RTN/SR/dither ordering); arXiv:2610.15139 (crossover near INT6-8); arXiv:2611.38968 (RTN+EF); E-0050 / G-0165 / C-0146", reason: "The mechanism (dropped small updates vs SR noise) is already published (2609.39185) and textbook; the bit-width crossover is located by 2610.15139. The only new part is per-head crossover spread, a stratum handled by a per-head mode setting. The strongest rival, 2611.12127's decay-band SR head selection, is omitted (κ is mostly a function of decay), and its own abstract says the Qwen3.5 effect is spread across heads. At 6 bits κ sends nearly all heads to RTN, so the mixed rule barely differs from uniform RTN. Bytes cannot be matched for EF (6+4 bits vs 6). The kill outcome is 'adopt the best uniform mode', which a plain sweep gives without κ. Route the uniform-mode choice to the hybrid stack decision (E-0054 / §2a survey). Revive only if κ predicts opposite modes within a decay band and is tested against the decay-band rule.", contribution: "A per-head RTN/SR/EF assignment from a dropped-update vs SR-noise ratio beats uniform modes at matched state bytes on Qwen3.5 (incremental: the mechanism is published and per-head SR selection already exists in 2611.12127)."}
```

Sources:
- [Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer (arXiv:2611.12127)](https://arxiv.org/abs/2611.12127)
- [Low-Discrepancy Dither for Quantized Recurrent State Caches (arXiv:2609.39185)](https://arxiv.org/abs/2609.39185)
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
