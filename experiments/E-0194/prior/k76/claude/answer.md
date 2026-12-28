```
VERDICT: GO. Nobody has published the gap: no work starts per-head state widths from the tightest-cap plan, or re-plans state precision at </think> from the current KV size and an answer-length bound, at a hard cap that charges KV and state together. Size unknown; the first measurement is X vs G and N at matched cap, by natural-end accuracy.

Closest works, all opened in full text:
- PM-KVQ, arXiv 2505.18610v2 (2026-07). §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". §3.2: Taylor sensitivity plus an integer program "subject to a given memory budget", solved offline. It shares step 2 (compress KV only when full). It differs at steps 1 and 3: no recurrent state, no reallocation during decoding, no phase.
- Joint KV + state quantization, arXiv 2611.38968 (2026-11). §2: "We use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work". §7.2: "We leave a mixed-precision scheme to future work." It shares the joint KV/state budget. It differs at step 1 (no per-head widths) and step 3 (one static setting, no answer phase).
- GGA+PW, arXiv 2610.39931 (2026-10). §4.1: "GGA determines head bit widths and FP16 pivots offline". App. B.5: "the bit width of every head are frozen". B.5 also leaves full-attention KV out of the budget. Its per-budget plans are solved separately and not nested (App. B.1, Tab. 2). It shares step 1 (gradient damage, per head) and differs at the tightest-cap anchor and at step 3.
- ThinKV, arXiv 2510.01290 (2025-10). §4.2: "We assign R, E, and T thought tokens to 8-, 4-, and 2-bit precision". It has no </think> boundary and no length estimator. Partly shares step 3.
- Downshift, arXiv 2612.18060 (2026-12). Abstract only: per-request KV precision follows "memory pressure". No state, no phase, no length bound. Partly shares step 2.

Ids from the files:
2505.18610 part (step 2 same) | 2611.38968 part (no per-head, no phase) | 2610.39931 part (step 1, static, KV excluded) | 2603.08727 ARKV part (step 2, KV only) | 2510.01290 part (step 3, thought type not phase) | 2612.18060 part (step 2) | 2611.29497 Gossamer part (step 2) | 2608.23599 part (one-way demotion, KV only) | 2607.16892 part (length quantile reserves memory, no precision change) | 2607.05316 part (remaining-length probe, not used for memory) | 2612.29580 different (diagnosis; supports need) | 2611.12127 different (16-bit state only) | 2610.15139 different (caution: at 32K a learned allocation was worth no more than dropping the state) | 2611.37751 RTAQ different (weights) | 2609.02029 different (KV windows, native state) | 2612.11997 different (weights).

Is the need real: yes. 2612.29580 reports that putting the slowest 10% of heads in FP32 removes 88% of the excess budget hits. 2611.38968 reports 4-bit state GSM8K at .045 vs .600 bf16. Today practitioners pick one uniform KV/state pair (2611.38968), or a static GGA state plan beside fixed KV.

Strongest method to compare with: GGA+PW per-head DP on the bytes left beside PM-KVQ progressive KV, re-solved separately for each cap.

Settings:
- PM-KVQ widths: the paper uses 16>8>4>2 (§3.1); ours are 4>3>2, so not the paper's arm. Size unknown.
- PM-KVQ also keeps the first token exact; ours does not, so it departs.
- 2611.38968 uses error feedback: 6-bit state GSM8K .105 → .560 (§6.6). Our arm S leaves it out, which changes that arm's standing.
- GGA budget leaves KV out (B.5); our joint ledger is ours, not the paper's.
- Sampling, PW queue, clip/lambda: inherited.
- The rest: no published value found.

Seen only in search listings: DAMP 2608.27513, QBitDelta (Research Square), RateQuant 2605.06675 (greedy, so nested by construction; KV only), Crystal-KV 2601.16986, S3 2306.06000. Would not open: the 2611.38968 PDF and the PM-KVQ abstract page (I read their HTML versions instead). Downshift was read from its abstract only.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [2611.38968](https://arxiv.org/html/2611.38968) · [GGA+PW](https://arxiv.org/html/2610.39931) · [ThinKV](https://arxiv.org/html/2510.01290) · [Downshift](https://arxiv.org/abs/2612.18060) · [DAMP](https://arxiv.org/abs/2608.27513) · [RateQuant](https://arxiv.org/pdf/2605.06675) · [Crystal-KV](https://arxiv.org/html/2601.16986v1) · [Robust KV reservation](https://arxiv.org/pdf/2607.16892) · [S3](https://arxiv.org/pdf/2306.06000) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1)
