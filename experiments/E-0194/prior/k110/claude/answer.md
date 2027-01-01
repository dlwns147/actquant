```
VERDICT: GO — the "solving or only finishing" part is already published: it is finishing. What is still open is which heads may forget and which must remember, at 2–8-bit state, told from the head alone. Nobody has measured that (size unknown). The only measured head-subset effect is the slowest 10% of heads shortened at fp32: +7.5 pp on Qwen3.5-9B (2612.29580 App. E, Table 16).

Closest works (full text opened):
- 2612.29580 Cannot Forget, Cannot Stop (2026-12), https://arxiv.org/html/2612.29580. App. E Table 16: "fp32, slowest 10% shortened" 65.8% vs 58.3%, budget hits −10.7 pp. §4.3: decay "predicts each head's measured update loss with a rank correlation of at least 0.96". App. C: "The accuracy loss … stems from answers that never finish". Shares: slow heads are where forgetting matters, and the gain comes from finishing. Differs at the head-map step: only the slowest 10% are shortened. No fast or random heads are shortened. No low-bit state.
- 2611.40077 Forget Faster (2026-11), https://arxiv.org/html/2611.40077. §4.3: "most of the 2B model's net gain … comes from responses that now finish". Limitations: "accuracy among finished responses fell in eight of the nine development settings". At an 81,920-token budget there is no accuracy change (App. D). It edits every head; "edits restricted to some layers" are untested.
- 2611.38968 Joint KV/State (2026-11), https://arxiv.org/html/2611.38968. §7.2: "The decay half-life does not order the layers" (Spearman −0.08, p=.78). This warns that a head rule based on decay alone may fail at low bit.

Ids:
2612.29580 part (head step) | 2611.40077 part (finishing settled; no head step) | 2611.38968 part (decay does not predict layer sensitivity) | 2611.12127 part (finishing, not heads) | 2611.37751 RTAQ part (termination-critical parts, MoE weights) | 2510.08525 RLKV part (head value needs reward labels) | 2610.39931, 2608.27513, 2609.38169, 2609.30950, 2610.29545 different (they reduce damage; none allows forgetting) | 2610.15139, 2612.11997, 2612.12635, 2606.02011 different | 2612.07603, 2608.30386, 2612.41054 different | Jeevash23 part (imposed half-life, short text; listing only) | 2504.16053 LongMamba part (global vs local channels) | 2612.33476 FisherQuant part (static </think> probes fail, §6.2; via note) | 2612.13272 part (a few heads dominate retention; seen only in a listing).

Is the need real: yes. Anyone at a fixed cap with 2–8-bit state must choose where to spend state bits. Today they keep the slowest heads high (2612.29580), shorten them, or apply κ=2 globally.

Strongest baseline: κ=2 on all heads (2611.40077) plus the slowest 10% shortened by update-loss share (2612.29580). A head map must beat both, and also a random-subset shortening arm.

Settings that published work sets differently or shows to matter:
- Cap / metric ("right by natural end"): the forgetting gain is a budget effect. It vanishes at 81,920 tokens (2611.40077 App. D). At 64K, half of the bf16 loss returns (2612.29580 §4.3). At your class lengths, the forgetting gain will mostly measure finishing.
- Item choice (the original ends near the class length): 14.9 of 37.9 excess budget-hit points already contain the correct answer (2612.29580 App. C). Your reach190 split is needed.
- Added forgetting: κ=2 on every head (2611.40077) vs per-head shortening by the 1−l share (2612.29580). Both are published, and they differ in kind.
- State codec error feedback: 6-bit state .105→.560 with it (2611.38968). It was left out in S (inherited).
- Exact window: PM-KVQ keeps the first token exact too (inherited).
- Weights, KV code, sampling, PM-KVQ/GGA ports: no published work sets these differently.

Not opened: the 2612.29580 App. G rows for 9B (Table 21 has none). The last part of App. F in 2611.40077 was cut off.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580), [2611.40077](https://arxiv.org/html/2611.40077), [2611.38968](https://arxiv.org/html/2611.38968), [2612.13272 (search listing)](https://arxiv.org/pdf/2612.13272), [2611.32039 (search listing)](https://arxiv.org/pdf/2611.32039)
