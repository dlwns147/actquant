```text
PARTLY

Opened — [Lost in Rounding](https://arxiv.org/pdf/2611.12127), November 2026, Tables 1–3. The effect is real. BF16 nearest rounding lengthened reasoning in five of six models. Qwen3.5-9B generated 26.5% more tokens, with 32K budget hits rising from 118 to 223 of 590. Stochastic rounding reduced hits to 111.

Opened — [Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026, Appendix D, Table 11. The identical-prefix experiment already exists. Replaying 16 long FP32 trajectories per model, BF16 reduced log p(</think>) at the original stopping position by 1.59 nats (4B) and 1.87 (9B). Stretching versus shortening slow-head memory shifted it by −0.60 versus +0.16 nats on 9B. This establishes directional sensitivity.

What remains matters. The paper measures total next-token KL and closing probability at selected stops. It neither separates closing hazard from the conditional nonclosing distribution across prefixes nor reverses the actual quantization-error vector. Consequently, which channel drives excess length and whether the response is sign-reversible remain unresolved.

Strongest mixed-precision baseline — December Table 1. Protecting the slowest 10% of heads in FP32 eliminated 88% of excess budget hits. Table 12 reports 0.962 rank correlation between decay-only predictions and measured update loss. Also compare same-width stochastic rounding and FP32-scaled remainder storage.

Listing only — Joint KV-Cache and Recurrent-State Quantization (November 2026).
```