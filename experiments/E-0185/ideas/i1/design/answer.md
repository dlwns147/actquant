## 1. Evidence

**Published**
- **STEPQuant** ([2609.38169](https://arxiv.org/html/2609.38169); Qwen3.8-27B, Kimi-Linear-48B) re-quantizes the whole state at every step (Eq. 4). It prices error through the read: Δy = Σ g_i E_i with g = Aᵀq, row weight ω_i = E[g_i²] (Eqs. 9–10), which is a static second moment. Width goes by lifetime L_u (Eqs. 7–8). Table 1: INT4 12.73 vs STEPQuant@4bit 80.51 (FP32 80.60). It names deferred materialization only as future work.
- **Weyl dither** ([2609.39185](https://arxiv.org/html/2609.39185); Mamba, Granite hybrids) rejects noise shaping because the stored residual "doubles the size of a state cache" (Sec. 7), leaving the rounding threshold as the only choice at equal storage. Lemma 2: per-write MSE is s²/12 for nearest and s²/6 for dither. Sec. 6.5 has a variant that quantizes only every 8th write.
- **DeltaLog** ([2608.15533](https://arxiv.org/html/2608.15533); GDN, KDA, RWKV6) is a speed method with an FP32 base. One GDN step is a lazy scalar decay plus one rank-1 term k_t·u_tᵀ with u_t = β_t(v_t − S_{t−1}ᵀk_t), so the erase shares the key factor. Logical state: Eq. 7. Merge every M = 8 (Table 3). Kernel 1.34–1.60× on H200 (Sec. 5.2). No quantized base, no accuracy claim.
- **Joint KV + state** ([2611.38968](https://arxiv.org/abs/2611.38968); Qwen3.5 0.8–9B): its abstract ties the cited results to error feedback (8-bit state without it: GSM8K 0.600 → 0.345; Qwen3.5-4B is lossless at 8-bit with it). I read only the abstract.

**Ours**
- Quad "transforms and re-encodes the old matrix every decode step, retaining eight pure writes" (`process/ideas/1220-0719-G_80-S2/B.md:6`), i.e. 512 encodes per head per 512 writes (`B.md:7`).
- The 8-slot queue is already paid for: 2 × (786,432 + 24,576) B of 6,998,272 (`E-0170/results/probes/p1.md:24`).
- Damage is made by ongoing writes. On Weq, Past = −8.3 [−22.9, +4.2] and Future = +41.7 [+20.8, +64.6] (`E-0184/results/d1/finding_donor.md:19`).
- Stopping quantization at the first answer token restores Zebra parsing from 27.1 % to 100 % (`E-0184/results/exp3/finding.md:9,15`).
- Corrected exit rescue on 24 capped histories: all layers +25.0 [8.3, 41.7], layers 11,12,14 +27.1 [12.5, 41.7], W+ +33.3 (`finding_d1.md:28–31`).
- Replay state-error size did not predict accuracy (`tried.md:33`, E-0175).
- Quad costs about 60 integer operations per element per token and runs at 2,768 tok/s against 3,648 for nearest rounding (`p1.md:26`).

## 2. Gap

Every published and tried method chooses the **width per head** (STEP, GGA, PACE, HX1017, DB7, C5-DP) or the **per-element rounding threshold** (nearest, SR, Weyl, quad). All of them keep one design fixed: dense re-encoding of the whole matrix at every token.

Our records say the damage is the stream of fresh write residuals, not the stored error. STEP's ω_i cannot express this: it is a time-averaged weight, while the delta rule itself shrinks the error along a just-written key by (1 − β_t), and the per-token re-encode then re-injects white residual in that same direction.

**Open question:** is the exit and format damage set by how often white residual is re-injected into directions that upcoming queries read, or by the per-read residual size, which only width changes? No paper combines a quantized base with deferred materialization, and the one nearby remedy we recorded (B1, `tried.md:52`) was not run.

**Gain:**
- Upper bound on the panel: +25.0 pp exit rescue from stopping quantization, and W+ exceeds it at +33.3.
- Scorer noise on the same panel: CI half-width about ±15 pp (n = 24, K = 2).
- On the goal measure the gain is unknown. The nearest anchors are HX1017+quad at MATH 77.8 / Zebra 85.9 (`tried.md:35`) and state error explaining 0.95 / 0.91 of the cap gap (`tried.md:7`).

**"All-layer restore < layers 11,12,14":** the difference is 2.1 pp against intervals of ±15, and Exp 3 shows the opposite order (97.9 vs 62.5, `finding.md:8`). It is not an established fact. Compute the paired RJ − Rall interval on the existing rows (0 GPU-h) before explaining it.

## 3. Hypothesis

**H (read-visible re-injection).** Behavioural damage scales with the residual component along recently written keys, which later queries read and which the delta rule had just corrected. That component is renewed at full size s²/6 by every dense re-encode.

**Rival (size).** Damage follows the per-read residual magnitude, so only width matters and re-encode frequency and direction are irrelevant.

**Cheapest test.** The E-0184 D1 panel and stopq harness (br184q, p1, 24 capped + 16 finished histories, K = 2; about 1,030 s per job), with interventions on layers 11,12,14 only. Tile is 128 × 128, K_8 = span of the last 8 keys:
- **V:** quad as now, then restore the exact residual component along K_8. Size falls by at most 8/128 = 6 %; the visible part is removed.
- **Z:** restore everything except the component along K_8. Size falls by at least 94 %; the visible part is kept.
- **M8:** re-encode only every 8th step, exact in between.

| | V rescue | Z rescue | M8 |
|---|---|---|---|
| H predicts | ≥ 1/3 of RJ (≥ 9 pp, CI excluding 0) | null | ≈ V |
| Rival predicts | null | ≈ RJ | null |

**H is killed** if V is null while Z rescues. The token/error swap 2×2 in the question is not needed for this.

## 4. Idea: quantized-base delta log (block-merged state)

**Wrong decision.** At every token quad re-rounds all 16,384 elements of a head to absorb a change that is exactly one scalar and one rank-1 term.

**Design.** Same codes, widths (HX1017), quad dither and bytes.
1. **Decay:** multiply the head's existing stored scale factor in place. No element is re-rounded and no field is added.
2. **Queue:** the 8 slots hold (k_t, u_t) with u_t = β_t(v_t − S̃_{t−1}ᵀk_t), instead of pure writes (k_t, v_t). Same slots and format.
3. **Read:** o_t = gain · decode(S̄)ᵀq_t + Σ_i (k_i·q_t)·u_i. A base decode and matvec already happen each step for the erase.
4. **Merge:** every 8th step fold the log into the base and encode once with quad. The dither phase counts merges.

**Worked case.** A 2-bit head in layer 12 over the 512-write replay (`B.md:7`). Per-encode dither variance is s²/6 (Weyl paper, Lemma 2); erase is ignored in the arithmetic below.

| | Quad | Delta log |
|---|---|---|
| Dense encodes | 512 | 64 |
| Error along a key written since the last merge | renewed at s²/6 every step | shrinks by (1 − β) per write of that key, stored exactly in u |
| Accumulated variance, retention a = 0.99 | (s²/6)/(1 − a²) = 50.3 units | (s²/6)/(1 − a¹⁶) = 6.7 units |
| Accumulated variance, a = 0.5 | 1.33 units | 1.00 units |

**Cost.**
- Persistent bytes: zero added, provided the two assumptions below hold.
- Encode operations: about 33 → about 4 per element per token. Decode is unchanged.
- tok/s: unknown; measure with `kbench170.py`. DeltaLog's 1.34–1.60× is for an FP32 base.
- Build: about 3 engineering days by analogy with B1's estimate.
- Scoring: about 7 GPU-h (E-0170 projection, `p1.md:30`).

**Assumptions to measure first, on replay:**
- u_t survives FP8 slots. DeltaLog keeps it in FP32 to avoid cancellation (Sec. 3.4).
- The stored scale factor is a float that decay can multiply into.

**Prediction.** Unknown for both arms on the goal measure; the incumbent is 77.8 / 85.9. Run test M8 first. Its rescue on the panel is the forecast, with a ceiling near +25 to +33 pp exit.

**Retire if** M8 and V are null, or MATH/Zebra accuracy at equal bytes has a paired upper bound below +2 pp over HX1017+quad.

**Control.** If the gain is really from write retention rather than fewer re-injections, the same block-flush queue with a per-token base re-encode will give the same gain. Block merging keeps a write exact for 1–8 steps (mean 4.5), against a rolling 8 now.

**Nearest published method by decision.** DeltaLog decides when to materialize, for speed, on an FP32 base. Here the same deferral decides when rounding error enters a low-bit base, and the delta rule's erase acts as error feedback that needs no stored residual, which the Weyl paper (Sec. 7) says noise shaping would require.

**Against `tried.md` B1 (not run).** B1 halved encodes and cut the queue to 6 slots. This folds the erase into the value factor, so there are 8× fewer encodes with all 8 slots kept.
