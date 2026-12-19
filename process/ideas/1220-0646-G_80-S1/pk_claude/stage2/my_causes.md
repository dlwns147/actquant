**Note first:** this folder has no `before.md` or `result.md`. So I used E-0170 (quad dither at DB7's fixed allocation) as the first trial. Its frozen forecast was +1 to +5 pp MATH. It scored **+16.29 ± 1.15**, missing the upper end by **11.3 pp**. The forecast assumed accuracy follows squared state error. Replay error fell only 22–30%, yet caps fell 17.74 pp. That assumption failed.

**The quantity that is closed to my angle:** every method and failed attempt chooses the **per-head width** by pricing squared residual energy (Eq. 8, PACE, STEP, A1, B1). HX1017 costs **2.88×** DB7 under Eq. 8 and still wins by 14 pp. So snapshot error energy is the wrong thing to price.

**What goes wrong first.** All 12 saved discordant pairs had a capped loser, in both directions. In the two DB7-lose cases (`algebra|1026`, `|1083`), DB7 had already reached 10/7 and 2.33. It then kept rechecking and redoing the root computation until the cap. In the two HX1017-lose cases (`|1003`, `|1037`), HX1017 found "4 < log < 5" and "h = 4", then kept saying "Let's verify…".

Among finished answers, accuracy barely moves: 97.39 → 96.93 MATH and 97.52 → 97.94 ZebraLogic. The caps carry the gap. In E-0153's capped cells, 72–80% already contained the gold answer, first seen at a median of ~3,253 tokens.

**What the flat breakdowns rule out:**
- **KV:** K3 on/off replay rankings agree (ρ 0.997).
- **Scale drift:** the L22 H16 drift slope is the same in both plans (+2.30 vs +2.28 per 1K tokens). Taking scales from an fp32 shadow removed the drift but *raised* JSD.
- **Long-input fragility:** RULER is flat.
- **Length:** HX1017 leads in all four length bins.

---

## C1 — Re-rounding swallows small writes, so the model never records that it is done

**Mechanism.** At each PW-S8 flush, a 2-bit head is rounded again by nearest rounding: S ← Q(aᴰS + U). Here a is the head's decay, D = 8 tokens and U is the summed queued write. Nearest rounding returns the same code when the state barely moves (Q(Q(x)) = Q(x)). So any element whose update satisfies

  |Uᵢⱼ| < Δᵢⱼ/2,  with Δ = (row/column range)/3,

is lost outright, flush after flush. Late in a trace the writes are small. That is exactly where the model would write "checked, answer stands". Those writes vanish, the state never records the check, and the model loops on it until the cap.

Subtractive dither makes the expected reconstruction equal to the true value, so these updates survive on average. That is why both quad and iid cut caps (−17.7 and −13.1 pp). HX1017 gives layers 10–17 3-bit heads, so Δ is 3× smaller there and fewer writes are swallowed. That transplant alone was worth +17.9 pp.

**Predicts.** The bias builds up over time, so quad's replay error reduction should keep growing with writes. Measured reduction:

| Corpus | Write 63 | Write 255 | Write 511 |
|---|---:|---:|---:|
| DeepScaleR | −5% | 21.6% | 30.1% |
| ZebraLogic | −0.7% | 23.8% | 29.2% |

The ratio of quad to nearest error went from 0.784 to 0.699 on DeepScaleR, a factor of 0.892 per doubling, so α = 0.165. On ZebraLogic it went from 0.762 to 0.708, a factor of 0.929, so α = 0.106. Carrying the trend forward, quad should reduce error by **≈38% / ≈34%** at write 1,023, and by ≥44% at write 2,047.

**Rival (C2) predicts** a plateau at or below ~30%, because rounding noise stops growing once it reaches its steady state.

**Refuted by:** an E-0170 p1-style forced replay at 1,023 writes showing ≤30%.

**Explains:** 1026, 1083, 1003 and 1037 (all four are "answer reached, no stop"); the 72–80% gold-detected caps; why dither helps MATH while adding noise; and why the forecast missed by 11 pp.

**Leaves unexplained:** quad's ZebraLogic finished-wrong share rose by **10.07 pp**. If rescued ZebraLogic caps were like MATH (20–28% without a gold conclusion), C1 allows at most 0.28 × 12.36 = **3.5 pp**. It misses by ≥6.6 pp.

**Share:** 0.72–0.80 × 14.78 pp of cap gap ≈ **10.6–11.8 pp MATH** (derived; the gold-detection rate comes from E-0153's panel, not E-0169).

## C2 — Repeated rounding noise piles up in long-memory heads and corrupts content

**Mechanism.** Every flush that really changes the state adds a fresh rounding error of variance Δ²/12. In a head with per-token decay a, that error adds up to

  σ² ≈ (Δ²/12) / (1 − a²ᴰ).

In long-memory heads, a → 1 and the error grows large. This is PACE's law. Here it is treated as a statement about what gets stored, not as a width price. The error corrupts content the answer needs: grid assignments, intermediate values. The run then either finishes wrong or keeps re-deriving and never reaches an answer.

Dither removes bias but adds independent noise at every flush, so it makes this channel *worse*. That fits ZebraLogic finished accuracy: 97.52% nearest, 85.68% quad, 81.90% iid (iid is the noisiest). HX1017 widens heads in layers 10–17, which shrinks Δ² by 9× and fixes both caps and content (97.94%).

**Predicts.** Quad's replay error reduction plateaus. And the heads HX1017 widened in layers 10–17 should have a higher mean 1/(1 − a¹⁶) than the heads it narrowed. The gap would be ≥2× if those heads carry most of the 10–17 transplant gain. That 2× is a guess; the gate values are not in the records I read.

**Rival (C1)** predicts no link to decay, only to write size relative to Δ.

**Refuted by:** gate statistics for the exchanged HX1017/DB7 heads showing equal decay (CPU only), or replay reduction still growing past write 511.

**Explains:** the ZebraLogic finished-wrong jump under dither; iid doing worse than quad; and caps without any gold conclusion (20–28%).

**Leaves unexplained:** why dither, which adds noise, cut MATH caps by 17.7 pp; and the four "answer reached" cases.

**Share:** 0.20–0.28 × 14.78 ≈ **3.0–4.1 pp MATH** (derived). On ZebraLogic, most of the 9.80 pp (guess: no gold-detection rate exists for ZebraLogic).

The two causes lead to opposite remedies. C1 calls for removing the bias in how the state is updated. C2 calls for limiting how noise builds up in what is stored for long-memory heads. A remedy for one alone repeats quad's ZebraLogic trade-off.

```causes
causes:
- {id: C1, mechanism: "Idempotent nearest re-rounding at each PW-S8 flush discards element updates with |U_ij|<Δ_ij/2 in 2-bit heads; late small 'check done' writes are lost, the state never records completion, and the model re-verifies until the 16,384 cap", predicts: "quad-vs-nearest replay squared-error reduction keeps growing: ≈38% (DeepScaleR) / ≈34% (ZebraLogic) at write 1,023 from the 255→511 trend (ratio 0.784→0.699, α=0.165; 0.762→0.708, α=0.106), E-0170 p1 replay", rival_predicts: "plateau ≤30% beyond write 511 (steady-state noise)", refuted_by: "E-0170 p1-style forced replay extended to 1,023 writes showing ≤30% reduction", share: "≈10.6–11.8 of 14.09 pp MATH (0.72–0.80 gold-detected × 14.78 pp cap gap) (derived)"}
- {id: C2, mechanism: "Each state-changing flush adds fresh rounding noise of variance Δ²/12, which builds up as (Δ²/12)/(1−a^{2D}) in long-memory heads; content (grid assignments, intermediate values) is corrupted, giving wrong finishes or caps that never reach an answer; dither worsens this channel, extra width in layers 10–17 fixes it", predicts: "HX1017's widened layer-10–17 heads have ≥2× the mean 1/(1−a^16) of the heads it narrowed; quad's ZebraLogic finished-wrong rise ≈ observed 10.07 pp, whereas C1 bounds it at ≤3.5 pp (0.28×12.36)", rival_predicts: "no link between exchanged heads and decay; finished-wrong rise ≤3.5 pp", refuted_by: "gate statistics of the HX1017-vs-DB7 exchanged heads showing equal decay, or replay reduction still growing past write 511", share: "≈3.0–4.1 pp MATH (0.20–0.28 × 14.78) (derived); most of 9.80 pp ZebraLogic (guess)"}
```
