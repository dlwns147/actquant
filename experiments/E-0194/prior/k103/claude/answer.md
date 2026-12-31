```
VERDICT: GO — no published work chooses nearest vs stochastic rounding per head and width by predicted damage, while the sign of SR−RTN flips across mixer, model and width (2611.01864 Tab. 6; 2611.38968 App. C; 2609.39185 Tab. 1). The size of the gain over the best single rounding mode is unknown, so measuring it is the first step.

Steps: (1) replay each head at each width under nearest and under stochastic rounding (SR); (2) predict the damage; keep the lower mode per (head, width); (3) put the chosen cost into a joint state+KV allocation under the cap.

Closest works (HTML; arXiv PDFs would not open; 2612.29580, 2611.01864, 2610.39931 read to 100k chars):
- 2611.01864 (Nov 2026) Tab. 6: SR better than RTN on the hybrids, but GDN "Worse at both" (INT8 .0000→.0001, INT6 .0041→.0048). Text: "the results are mixed, likely because SR can introduce larger fresh rounding errors than RTN." Shares 1. Mode fixed (LoReS always SR). No 2, 3.
- 2611.38968 (Nov 2026) §7.3: "Stochastic rounding is the worst option of all, five times the deterministic cost (+5.248 at 4 bits, +0.851 at 6 bits)" (0.8B). Shares 1, 3 (Eq. b_kv·|KV|+b_s·|S| ≤ B, grid). Uniform widths and mode.
- 2612.29580 (Dec 2026) Tab. 6: bf16 RTN −19.8, SR +0.8 (9B). Picks the 10 % of heads that lose the most updates for fp32 (App. A). Per-head step 1, but 16-bit only, no mode choice, no KV.
- 2609.39185 (Sep 2026) §6.2: Weyl dither "only on the 25% of entries with the longest memory, and sr everywhere else, keeps 75–87% of the full gain". Granite: RTN beats SR (INT8 7.69 vs 22.7). This mixes modes, but per entry by memory length, not by damage. No KV.
- 2610.39931 GGA+PW (Oct 2026): Eq. 8 cost + DP per head; KV excluded. Shares 3 (state side). Mode not stated.

Ids:
2611.12127 part (1, 16-bit) | 2611.01864 part (1) | 2612.29580 part (1, per-head) | 2610.15709 part (2: per-element rule from write sign) | 2604.12374 part (1, FP16) | 2609.25053 different | 2610.15139 different | 2611.38968 part (1, 3) | 2608.30310 different | 2611.07552 different (3, rank) | 2505.18610 part (3, KV only) | 2609.39185 part (2, per entry) | 2610.39931 part (3) | 2609.30950 part (3) | 2609.24298 different | 2606.15007 part (1) | 2609.02029 different | 2610.25431 different | 2609.38169 part (3) | 2612.07603 different | 2609.07966 different | 2612.10955 different | 2612.23920 different | 2611.04137 part (1 replay, 3; KV only) | 2610.05685 different | 2612.12939 different | 2610.36950 different | 2609.33536 different | 2612.18060 different | 2612.21548 different | b47jrUdTcU different | 2611.28318 different | 2610.29545 part (state codec) | emnlp-2061 different | 2608.27513 part (3) | 2610.16020 different | 2609.04434 different | 2612.40477 different | 2606.02011 different | 2607.28495 different
near_rest (295 KB file, grepped only, listing only): 2610.13778 ReplaySSM part (FP8+SR update) | carrykernel different | sglang#51531 different | 2608.15914 different | 2603.06060 different | 2512.01953 different

Is the need real: yes. A W4 hybrid under a cap needs low-bit state. Today people pick one mode for the whole model: SR or FP16+SR (Nemotron), RTN with error feedback (2611.38968), or GGA+PW.

Comparators: arm G (GGA+PW DP), run once all-nearest and once all-SR at the same plan, plus Weyl dither.

Settings published work sets otherwise:
- State rounding nearest in N, G, S: 2612.29580 sets SR (+20 pp at bf16). 2611.38968 sets RTN (SR 5x worse).
- Error feedback dropped in S: 2611.38968 (4-bit .045→.345). Marked inherited.
- Exact window: PM-KVQ also keeps the first token exact. Marked inherited.
Others (weights, items, sampling, cap, KV code, metric): none found set otherwise.
```

I read only the three local files and opened five papers. Three of them I read only up to the first 100k characters.

Sources:
- [2611.01864](https://arxiv.org/html/2611.01864)
- [2611.38968](https://arxiv.org/html/2611.38968)
- [2612.29580](https://arxiv.org/html/2612.29580)
- [2609.39185](https://arxiv.org/html/2609.39185)
- [2610.39931](https://arxiv.org/html/2610.39931)
- [hybridquant](https://github.com/skytinstone/hybridquant) (seen only in a search listing)
- [2502.01199](https://arxiv.org/html/2502.01199) (seen only in a search listing)
- [AdaRound 2004.10568](https://arxiv.org/pdf/2004.10568) (seen only in a search listing)
