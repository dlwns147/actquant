The best existing method still loses a measured amount, so the verdict is GO. But nothing I found says how much of that loss is malformed answers or omitted answers, so that split is the first thing to measure.

```
VERDICT: GO — Even the strongest published static per-head state allocation (GGA@44+PW-S8) still loses 12.7 AIME points on Qwen3.5-4B (74.00 vs FP32 86.67) and 2.7 on 9B (84.00 vs 86.67), arXiv 2610.39931 Table 1. Nobody has measured how much of that loss is malformed answers, omitted answers or failure to stop (size unknown), so that split is the first measurement.

Closest works:
- GGA+PW, arxiv.org/abs/2610.39931 (2026-10). §4.2/B.2: errors are measured at candidate widths {2,4,6,8} and weighted by loss gradients; 32 FP16 pivot heads are kept; "Both stages are solved by global dynamic programming"; at deployment it "directly uses the frozen pivot set and bit-width table". It counts cap and repetition stops (cap stops 36.66%→4.61% on 4B). Shares steps 2–3: measured cost at each width, one fixed table. Differs at step 1: heads are found by gradients on WikiText-2, not by answer-writing tests. "Responses without a final answer remain in the evaluation denominator" is all it says: omission is not reported as its own class, malformed answers not at all.
- STEPQuant, arxiv.org/abs/2609.38169 (2026-09). Eq. 8 "min Σ_u L_u d_u(b_u)" (distortion at each width × lifetime weight); "retain the highest-risk units in FP16 as sparse pivots". Format is never measured; it only notes INT4 "can fail to produce valid answers".
- Cannot Forget, Cannot Stop, arxiv.org/abs/2612.29580 (2026-12). Table 1: keeping the slowest 10% of heads in fp32 "removes most of the degradation", 88% [77,99]; a random 10% removes −2%. Its Table 10 classes are "Finished wrong / Cut while thinking", with no format class. bf16 only.
- Forget Faster, Think Shorter, arxiv.org/abs/2611.40077 (2026-11). Scales decay "for every recurrent head in every recurrent layer"; κ=2 raises 2B MATH-Dev from 66.5 to 76.0, mostly through more traces finishing; accuracy among finished responses fell in 8/9 settings. This is the "forgetting helps it stop" step, done uniformly and with no protected heads.
- Quantizing Recurrent LMs Is Easier, arxiv.org/abs/2611.01864 (2026-11). §4.2: "promote the slowest-decaying half" of heads; ranked by decay, not by any task.

Ids from the files:
2610.39931 part (step 1) | 2609.38169 part (step 1) | 2612.29580 part (bf16; heads chosen by stalled updates) | 2611.40077 part (uniform, no quantization) | 2611.12127 part (bf16, no head roles) | 2608.27513 DAMP part (decay picks channels; listing only) | 2611.38968 part (uniform widths) | 2610.15139 / NeurIPS 173810 part (allocation by layer) | 2208.11580 OBC part (DP over measured losses, weights) | 2611.37751 RTAQ part (protects components near </think>, MoE weights) | 2606.02011 part (commitment failure, weights) | 2602.02195 part (head roles by rank, removal not precision) | 2609.30950 part | rStation/6 part (answer-opening format, KV) | 2612.07603, 2610.15709, 2612.11997, 2610.19934, 2606.00206 different (no per-head state allocation) | all other near.md ids different (KV or weight compression, or retrieval mechanics).

Is the need real? Yes. Hybrid serving stores state in bf16 or low bit (vLLM default bf16), and GGA/STEPQuant report large losses at 4 bits. Today people use STEPQuant, or GGA+PW with gradient-chosen pivots, or keep the state at bf16/fp32. Risk: GGA's pivots may already cover the heads your tests would find, and a faster-forgetting arm lowers accuracy on finished answers (2611.40077).

Strongest baseline: GGA@44+PW-S8 at matched packed bytes. Also report STEPQuant@4/6 and slowest-decay-half promotion.

Seen only in listings: DAMP, Lost in Rounding. The arXiv PDFs would not parse for 2611.40077, 2611.01864 or 2610.39931, so I used their HTML versions. Each HTML page was read only to ~100k characters (later appendices not read). The 2612.29580 abstract page gave the abstract only; its HTML opened.
```

Sources: [2610.39931](https://arxiv.org/html/2610.39931) · [2609.38169](https://arxiv.org/html/2609.38169) · [2612.29580](https://arxiv.org/html/2612.29580) · [2611.40077](https://arxiv.org/html/2611.40077) · [2611.01864](https://arxiv.org/html/2611.01864) · [2612.01267](https://arxiv.org/html/2612.01267) · [DAMP 2608.27513](https://arxiv.org/pdf/2608.27513) · [Lost in Rounding](https://www.opentrain.ai/papers/lost-in-rounding-bf16-recurrent-state-makes-hybrid-reasoning-models-think-longer--arxiv-2611.12127/)
