I've written the design note below; it is under 1,200 words. It proposes one design, but only after a cheap measurement it names. The accuracy gain is not measured yet, and the note says so.

---

## 1. Evidence

- **The decision every method makes.** For each unit (one state head, or one KV head's K or V), which width it gets and when it is lowered. That covers X, PM-KVQ, the GGA+PW split and 2611.38968 (facts.md:5, 16). So the width schedule, its price and the per-(head, width) constants b and c are all off-limits to this design.
- **Where X loses.** At r = .60, X is not ahead of PM-KVQ on a plain 8-bit state:
  - N8: +3.8 [-1.8, 9.3] (question.md:351).
  - N16: +3.8 [-1.4, 8.9] (question.md:355).
  - X's misses are texts still running at the target length, not texts that filled memory. Texts that end are 95–100 % right in every arm (facts.md:6).
- **Damage after a state cut builds up; a KV cut's damage does not.** At 4 bit the damage rate is .18 / .36 / .81 / 1 of the late rate at 64 / 256 / 1,024 / 2,048 tokens. After a KV cut it is flat (facts.md:10).
- **The write correction helps static plans more than it helps X.**
  - Static plans: +3.3 [2.1, 4.6] and +8.4 [3.8, 13.5] (facts.md:11).
  - Inside X: +3.0 [-2.8, 8.8] and +2.0 [-3.5, 7.5] (question.md:356, 358).
- **Why the mean-law fixes fail.** Erase is computed from the stored state, so a lost erase is asked for again. Equal loss of D and E keeps the resting point and only slows the head (facts.md:12). So the harmful part is *unequal* loss.
- **The loss that does harm is old content kept too long.** In a static plan with an otherwise exact state, setting only the 61 slow heads' surplus retention to zero gave:
  - closed +17.8 [13.2, 22.5] and right +12.8 [7.8, 18.2] (question.md:93);
  - MATH +18.2 (question.md:100).
  
  The write law also has a width-dependent forgetting term a (question.md:304).
- **The decay gate is a scalar.** In Gated DeltaNet, S_t = S_{t-1}·α_t(I − β k kᵀ) + β v kᵀ, and α_t is "a data-dependent scalar-valued decay term" ([2412.06464](https://arxiv.org/html/2412.06464v3), Eq. 10, §2.1).
- **What the literature does with decay.**
  - [LinQuant 2610.39418](https://arxiv.org/html/2610.39418) moves each token's scalar decay to the value side inside the chunk computation. It still quantizes "γ^C·S + H", meaning decay is applied to the stored state before rounding. It does not discuss rounding swallowing small decays.
  - [2611.01864](https://arxiv.org/html/2611.01864) treats decay only as something that damps error. Its remedies are stochastic rounding and decay-ranked promotion of heads.

## 2. Question, then problem

The working question becomes: **does re-rounding the decayed state at every token lose the decay of slow heads, in a way that depends on the history of cuts?**

**Mechanism.** A stored code q is multiplied by α and rounded again. If the row's scale is held up by fresh writes and (1 − α)|q| < ½, the rounded code is q again. The decay is lost, and it is lost again at every later token. Unlike a lost erase, asking again does not help, because the same sub-half-step change is asked for each time.

**Why it is specific to lowering during generation.**
- KV has no decay term, so a KV cut is one rounding and its damage is flat.
- A state cut changes the code magnitudes |q| that this condition depends on. It does so for content that was written at the higher width.
- X's a/b/c law is fitted per (head, width) on texts that were never cut, so it cannot follow the transient after a cut. That fits the build-up curve and the smaller correction gain inside X.

**Gain.**
- Upper bound measured in a static setting: +12.8 right.
- Inside X: unknown.
- Noise of the scorer: about ±5–6 points simultaneous on 400 paired texts.

**Cheapest settling measurement (< 0.5 GPU-h).** Use the step-200 closed-loop replay (768 heads, 2 texts, 3 and 4 bit), and add a replay that cuts from 8 → 4 bit at token 1,024. Record:
1. **Stagnation share:** the share of elements whose own E and erase contribution is below half a level and whose code nonetheless stayed unchanged.
2. **Fit of the a-law:** regress the measured a-law per (head, width) on (1 − ᾱ_h)·mean|q|.
3. **Signed projection:** project the state error after the cut onto the decayed cut content, α^t·M_cut.

## 3. Hypothesis

**Mine.** The build-up after a cut is surplus retention from swallowed decay. It predicts:
- a positive projection that grows like 1 − Πα;
- concentration in heads with high ᾱ.

**Rival.** Zero-mean re-rounding noise adding up through the recurrence (accumulated / independent = 1.7, facts.md:15). It predicts the same time constant but a projection near zero.

**Result that kills mine.** A projection consistent with 0, or stagnation explaining less than half of the a-law across heads.

**After the failed write correction.** If mine holds, the design below removes the decay part of the loss. The write-correction table only removes it on average, and not after a cut.

## 4. Idea: decay-separated state (DS)

**What is shared and dropped.** Every codec here stores codec(α·M + …), so decay passes through the rounding. DS takes decay out of the codes.

**Representation.** Per head, an fp32 scalar σ (4 B; 3 KB per sequence, 0.05 % of 5.75 MB, counted in the ledger). The state is S = σ·dec(Q), where Q is the existing codes plus their row/column scales at the same width.

**Per token:**
1. σ′ = α_t·σ, in fp32.
2. U = dec(Q)(I − β k kᵀ) + (β/σ′)·v kᵀ.
3. Q′ = codec_w(U). Same codec, same bits, same PW fp8 queue. Queue entries are stored already divided by σ′, so no decay is applied inside the queue.
4. The read output is σ′·(dec(Q′)·q).

**Renormalization.** When σ′ nears the bottom of fp32's range, or the fp16 scales near overflow, multiply σ by 2^e and the scales by 2^−e. This is exact; e follows from the number format and is not tuned.

**A cut w → w′.** Re-encode Q at w′; σ is untouched.

**Write correction.** b and c are refitted by the existing least-squares procedure, but b now carries only erase. The a term is zero by construction, at every width and after every cut, so no table is needed for it.

**Run-time cost.** Two scalar multiplies per head per token, inside the fused write (37.9 ms per step, question.md:316). Report tok/s next to the unchanged codec (CHARTER G-97).

**Worked case (illustrative; the codec's exact scale behaviour must come from the step 2 measurement).** A 4-bit slow head with α = 0.999, an element at code q = 5 whose row scale is held up by writes, and no E or erase on that element.
- X: round(0.999 × 5) = 5 at every token. After 1,024 tokens, exact keeps 0.999^1024 = 0.36 of the content and X keeps 1.0: 0.64 of it is surplus.
- DS: the code stays 5, σ carries the 0.36 exactly, and the read is exact.
- Before the cut, at 8 bit with q around 100, the same element stagnates only if (1 − α)·100 < ½, which holds here too. So the size of the transient depends on scale behaviour, which is what step 2 measures.

**This is not added forgetting.** DS makes forgetting equal to the original model's α, which the user's exclusion allows (facts.md:3).

**Predictions.**
- Mechanism:
  - |a| of served cells ≤ .01 (X: .053 mean absolute on changed heads, question.md:304);
  - the build-up curve flattens;
  - read error at 3 and 4 bit below nearest's .076 and .034.
- Accuracy: unknown until step 2 is measured.
  - Bounds from the records: up to +12.8 where surplus retention in slow heads dominates, which is the static evidence.
  - Possibly negative where 2-bit heads' extra forgetting currently helps closing (+10.3 right from HX1017's 22 heads, question.md:29), because DS removes that too.

**Incumbent.** X at r = .50 / .60: 64.2 / 75.2 at N4 and 58.2 / 66.5 at N8 (question.md:348–351). Score X + DS against X at the same four cells, 400 texts each, about the cost of the step-199 arms.

**What retires it.** Any of:
- the step-2 kill result;
- X + DS − X with an upper bound below +3 in both N8 cells;
- the |a| prediction failing.

**Simplest control.** X with a fitted per-(head, width) decay factor 1/(1 + a) applied to α (a table). If the control matches DS, the cause is mean decay loss and not its dependence on the history of cuts, and DS adds nothing.

**Nearest published method.** [LinQuant](https://arxiv.org/html/2610.39418) moves per-token scalar decay to the value side within a chunk but still rounds the decayed state. DS keeps the cumulative decay outside the codes, so decay never enters the rounding, across tokens and across width cuts.

**tried.md.** This repeats no line. The derived write (facts.md:12) fixed D and E jointly and left decay inside D. BDR (2610.15709) changes the rounding direction, not what is stored.

Sources:
- [Gated DeltaNet, arXiv 2412.06464](https://arxiv.org/html/2412.06464v3)
- [LinQuant, arXiv 2610.39418](https://arxiv.org/html/2610.39418)
- [Quantizing Recurrent LMs Is Easier Than You Think, arXiv 2611.01864](https://arxiv.org/html/2611.01864)
- [BDR / LRB lost writes, arXiv 2610.15709](https://arxiv.org/abs/2610.15709)
