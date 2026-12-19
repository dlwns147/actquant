I've written two remedies. Both change *when* a head's state is re-encoded, at the same widths and the same queue bytes. Neither touches the per-head width, which my angle closes.

The causes come from the first turn of this thread; I didn't reread `stage2/my_causes.md`. This folder has no `before.md` or `result.md`. So I wrote two remedies rather than one changed remedy, and E-0170 (quad dither at DB7's allocation) remains the trial the causes started from.

**The decision both remedies change.** The live PW-S8 path re-encodes the whole coded state at every decode step (E-0170 p1: "one [encode] per decode step"). Each step it does three things:
1. It drops the oldest of the 8 queued bf16 writes into the decoded state.
2. It refits the row and column scales.
3. It rounds every element to one of four levels, z ∈ {−3, −1, 1, 3}.

A two-bit head is therefore rounded about 16,000 times per answer. That is what causes both C1 (small writes are swallowed) and C2 (rounding noise builds up). GGA PW-S8, PACE, STEP, DB7, HX1017 and quad all keep this one-encode-per-step schedule.

---

## R1 — Fold the whole queue at once (fixed period of 8)

**Rule.** Let the queue fill to 8 entries.
- While it fills, decode steps read the decoded coded state plus the exact queued writes, exactly as now, and do no encode.
- When the 8th write arrives, apply the existing fold to all 8 entries in order, starting from the decoded state.
- Refit the scales once, encode once, and empty the queue.
- Prefill and chunk joins stay the same. A partly full queue at a chunk join is folded at the join.

This is KIVI's "keep in bf16 until the group is complete", applied to a recurrent state that gets rewritten in place.

**Why it removes the causes.**
- **C1:** an element is lost when its update over one encode period is under one level step (Δy < 1, with level spacing 2 in y). The update is now summed over 8 writes before rounding. It is about 2.8× larger if the writes are independent, and up to 8× larger if they point the same way.
- **C2:** there are 8× fewer rounding events. In a slow head (a → 1) the built-up noise is (Δ²/12)/(1 − a^{2D}) ≈ Δ²/(24 D(1 − a)), so it falls about 8×.
- **No dither:** no random noise is added, so ZebraLogic's finished answers should not be damaged the way quad and iid damaged them (85.68% / 81.90%).

**Worked example.** Take one element of a 2-bit head that gets +0.3 in y per token, all in the same direction, with decay near 1. These numbers are illustrative; the records have no per-element write sizes.
- **Today:** each step rounds the +0.3 away. After 8 tokens, 2.4 is lost and the code has not moved.
- **R1:** the fold adds 2.4, so the code moves up one level (+2) and only 0.4 is lost.

The raw cases fit this pattern. In `algebra|1026` and `|1083`, DB7 reached the answer but never recorded that the check was done, and looped.

**Repeat check.** None of the dropped ideas repeat here:
- Rank-1 carry added a carry state and was dropped at its 44.6% gate. R1 adds no state.
- Dither variants (golden-ratio, fixed) were closed. R1 uses no dither.
- G-0172's ring was a low-rank codec. R1 does not change the codec.

## R2 — Give queue slots to slow heads, based on decay

R1 uses a period of 8 for every head. But the noise term c/(1 − a_h^{2D}) barely depends on D in fast heads and is roughly proportional to 1/D in slow heads. R2 keeps the total queue size (6,144 slots, the same as 768 heads × 8) and moves slots to where they cut the most noise.

**Objective.** Choose D_h ∈ {1, …, 32} for each head h, with Σ_h D_h = 6,144, to minimize:

  Σ_h 1/(1 − ā_h^{2D_h})

Here 1/(1 − a^{2D}) is the head's built-up rounding noise relative to one re-encode. ā_h is the geometric mean of the head's GDN decay gate α_t over 512 nonbenchmark DeepScaleR prompts: one bf16 forward pass, without the β erasure term. Benchmark data is not used. Each term shrinks by less with every added slot, so a greedy rule that gives the next slot to the largest gain is exact. After that, run R1's fold with each head's own D_h.

**Worked example.** Compare a head with ā = 0.9 to one with ā = 0.999:

| Period D | ā = 0.9 noise | ā = 0.999 noise |
|---:|---:|---:|
| 4 | 1.23 | — |
| 8 | 1.03 | 62.8 |
| 12 | — | 42.2 |

- **R1** gives both heads 8 slots.
- **R2** moves 4 slots from the fast head to the slow one. The fast head goes from 1.03 to 1.23 (+0.20); the slow head goes from 62.8 to 42.2 (−20.6).

**Risk.** G-0172 found exact recent writes helped only fast heads (< 0.9). It tested a different codec, but if it carries over, R2's move hurts. The falsifier below catches that.

## Predictions (not computed from a model — please check against the outcome)

| Arm | MATH | ZebraLogic | Source |
|---|---:|---:|---|
| DB7 (incumbent) | 52.15% | 68.41% | E-0169 p5 |
| DB7+quad (control) | 68.44% | 70.70% | E-0170 fin |
| iid dither | 64.03% | 64.65% | E-0170 fin |
| R1 | **60 ± 6%** | **74 ± 4%** | derived, see below |
| R2 | R1 + 3 ± 3 | R1 + 3 ± 3 | guess |

The R1 figures are derived from the measured shares:
- **MATH:** caps fall by about half of quad's 17.74 pp, because the bias shrinks but is not removed. Finished accuracy stays at about 97%.
- **ZebraLogic:** caps fall about 8 pp, and finished accuracy stays at 97% or more.

**If the causes are wrong** and the exact recent window is what matters (average queue fill drops from 8 to 3.5), R1 lands at or below DB7 − 2 pp.

```remedies
remedies:
- name: "R1 whole-queue fold (re-encode once per 8 writes)"
  cause: "C1 swallowed writes and C2 build-up of rounding noise, both from re-encoding the whole 2-bit state at every decode step (E-0170 p1: one encode per step); in 72-80% of capped traces the gold answer was already present (E-0153 p5); dither cut caps 13-18 pp (E-0170 fin)"
  objective: "Encode only when the queue holds D=8 writes: S_code <- Q(fold(decode(S_code), w_1..w_8)), then empty the queue. Q = existing row/column fit plus nearest rounding to z in {-3,-1,1,3}. Rounding events per head fall 8x; the update summed before rounding grows sqrt(8) to 8x relative to the level step"
  changed_choice: "1) steps 1-7 after an encode: read decoded state plus exact queue, no encode; 2) step 8: fold all 8 entries in order, refit once, encode once, empty queue; 3) prefill pieces and chunk join: fold the partial queue at the join as now"
  incumbent_choice: "GGA PW-S8 / DB7 path: every decode step drops the oldest queued write into the state and re-encodes all elements"
  example: "Illustrative 2-bit element with +0.3 y per token in one direction (records have no per-element write sizes): incumbent rounds each +0.3 away, so the code never moves and 2.4 is lost per 8 tokens; R1 folds 2.4, the code moves one level (+2) and 0.4 is lost"
  predicted: "MATH 60 +- 6, ZebraLogic 74 +- 4, ZebraLogic finished accuracy >= 96 (derived from E-0169 p5 cap and finish shares and the E-0170 fin cap cut); DB7 52.15/68.41"
  rival_predicts: "If the exact recent window matters instead (average fill 8 -> 3.5): R1 <= DB7 - 2 on MATH; DB7 52.15/68.41"
  falsifier: "Paired R1 - DB7 MATH interval with lower bound <= 0, or ZebraLogic finished accuracy < 95% with caps cut"
  control: "DB7+quad (68.44/70.70) and DB7+iid (64.03/64.65), already scored on the same 930/546 items x 2 seeds"
  nearest_method: "PACE-4/8 rounds every d_P tokens with buffered writes but uses that period only to price which heads get 8 bits; KIVI holds bf16 tokens until a group completes. R1 changes the engine's re-encode schedule at fixed widths and fixed queue bytes"
  cost: "Kernel and ref163 oracle change to the drop/encode trigger, about 1-2 days; 0 extra state bytes; encode work about 1/8 per step, so state-kernel time should fall below 21 ms; scoring 2.66 GPU-h per plan, under 8 GPU-h with checks"
- name: "R2 decay-matched queue periods at fixed total queue bytes"
  cause: "C2: rounding noise builds up as (Delta^2/12)/(1-a^{2D}), large only in slow heads; a uniform queue spends slots where they buy nothing (fast heads)"
  objective: "minimize sum_h 1/(1 - abar_h^{2 D_h}) over D_h in {1..32}, subject to sum_h D_h = 6,144 (768 x 8); abar_h = geometric mean of the GDN decay gate alpha_t over 512 nonbenchmark DeepScaleR prompts; greedy by largest gain per slot is exact because each term shrinks by less per added slot"
  changed_choice: "1) measure abar_h with one bf16 pass; 2) greedily assign slots; 3) ragged queue layout with per-head offsets; 4) R1 fold with period D_h per head"
  incumbent_choice: "8 queue slots per head and a per-step encode for every head"
  example: "Head with abar 0.9 vs head with abar 0.999: R1 gives 8 and 8; R2 gives 4 and 12. Noise goes 1.03 -> 1.23 for the fast head and 62.8 -> 42.2 for the slow head"
  predicted: "R1 + 3 +- 3 pp on each task (guess)"
  rival_predicts: "If fast heads need the exact window (G-0172): R2 <= R1 - 2 on ZebraLogic"
  falsifier: "Paired R2 - R1 interval upper bound <= 0 on both tasks, or forced replay with no fall in the slow heads' own built-up error"
  control: "R1 (uniform D = 8)"
  nearest_method: "Research note 261220-0058 named queue length as a second allocation variable but gave no rule; PACE prices widths from d_P. R2 sets each head's re-encode period from its decay at fixed widths"
  cost: "R1 plus ragged queue offsets (768 x 2 B, once per model); one decay pass of about 0.2 GPU-h; scoring 2.66 GPU-h"
```
