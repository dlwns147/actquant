# Codex: GO
```text
VERDICT: GO — Whether choosing the rounding rule separately for each head and width improves naturally completed correct answers over the best fixed rounding rule under the same joint memory cap remains unmeasured. Size unknown.

The proposed decisions
1. Replay identical inputs through nearest (RTN) and stochastic rounding (SR) at each candidate state width.
2. Estimate accumulated damage and retain the cheaper-in-damage rule for each head and width.
3. Allocate state and KV bytes jointly using those costs.
4. Evaluate free generation under the cap.

Closest published work, full texts opened

November 2026 — Lost in Rounding
https://arxiv.org/pdf/2611.12127
§3: “A per-head mask applies SR to listed heads and RTN to the rest.” Already implements selective rounding. Table 5 is the strongest warning: selecting 864 heads by teacher-forced KL leaves nine capped generations versus one by decay band. Fixed bf16, no width search.

November 2026 — Quantizing Recurrent Language Models Is Easier Than You Think
https://arxiv.org/pdf/2611.01864
Appendix G, Table 20: “Stochastic rounding outperforms round-to-nearest for all three models.” Qwen-3.5 INT8 AIME rises from 54.0% to 79.5%. Compares whole-model rules; §4.3 explains accumulated error correlations.

October 2026 — Global Gradient-aware Allocation
https://arxiv.org/pdf/2610.39931
§3: “GGA constructs a loss-sensitive cost for each head and candidate bit width”. Appendix B.2 solves allocation by dynamic programming. Uses calibrated snapshots without choosing between replayed rounding trajectories or allocating KV.

November 2026 — Joint KV-Cache and Recurrent-State Quantization
https://arxiv.org/pdf/2611.38968
§4.3: “Every configuration in this paper is evaluated both with plain rounding (RTN) and with error feedback (EF)”. Searches uniform width pairs. EF requires another 16 bits per state element.

December 2026 — Cannot Forget, Cannot Stop
https://arxiv.org/pdf/2612.29580
Appendix D, Table 11: “Replay of 16 long responses per model.” Qwen3.5-9B late KL falls from 7.56 to 0.36 thousandths of a nat with bf16 SR. Replay diagnoses stores without selecting head-width rules.

Candidate IDs (* = local listing only)
2611.12127 | part | selective SR at fixed width
2611.01864 | part | compares rounding trajectories globally
2612.29580 | part | matched replay and selective precision
2610.39931 | part | head-width costs and state allocation
2611.38968 | part | joint uniform memory frontier
2604.12374* | part | global FP16 SR
2606.15007* | part | deployed FP16 SR
2610.15709* | part | directional rounding per update
2609.39185* | part | alternative rounding sequence
2610.15139* | part | feedback changes replay damage
2609.30950* | part | propagated head-width distortion
2609.38169* | part | lifetime-weighted head allocation
2608.27513* | part | decay-based precision selection
2610.29545* | part | calibrated head protection
2609.38166* | part | buffered state writes
2609.04490* | part | recurrent writeback comparisons
2610.39418* | different | transforms the state
2611.07552* | different | projects the state
2608.30386* | different | compresses checkpoints
2610.36617* | part | allocates state rank
2612.07603* | different | exact active state
2505.18610* | part | progressive KV allocation
2611.04137* | part | replay-profiled KV knapsack
2612.40477* | part | measured KV configuration search
2610.25431* | part | cache allocation search
2609.07966* | part | predicts budgeted KV policies
2609.02029* | part | hybrid KV head budgets
2609.24298* | part | joint KV bit-rank choices
2605.06675* | part | KV rate-distortion allocation
2605.08317* | part | joint KV eviction and precision
2610.18642* | part | calibrated KV allocation
2612.22714* | part | query-weighted KV distortion
2502.04420* | part | layerwise KV precision search
2605.18475* | part | global module-width allocation
2611.35589* | part | Fisher-weighted candidate damage
2208.11580* | part | measured candidate costs and allocation
2611.28318* | part | equal-byte precision search
2610.16020* | different | inherited-error compensation
2603.06060* | different | stochastic rounding arithmetic
github:HallerPatrick/StateQuant | part | implements separate rounding and allocation methods

The need is real. Hybrid inference operators already use stochastic stores and calibrated state allocation. The first measurement should compare identical joint optimizers with all-RTN, all-SR, decay-selected SR and replay-selected SR, alongside GGA+PW and a tuned uniform joint frontier. Measure peak bytes and held-out natural-end accuracy. The supplied PM-KVQ port omits its sensitivity optimization.

Settings that matter
State codec — GGA Table 1, 4B: PW-S8 raises 50.92% to 69.83%.
Exact window — PM-KVQ additionally protects the first token (*); isolated effect unknown.
Joint grid — §5 uses KV 16/8/4/3/2 and state 16/8/6/5/4; §6.3 KV4/S6 loss falls from +0.091 to +0.044 nats with EF.
Inherited sampling, correction clip .5 and lambda .05 — effects unverified.
Remaining settings — W4, item selection, cap, KV signs, forgetting and stopping criterion lack matched evidence here.

All five selected PDFs opened.
```

# Claude: GO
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

