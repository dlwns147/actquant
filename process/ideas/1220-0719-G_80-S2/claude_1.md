**No first trial exists in this folder.** There is no `before.md` or `result.md`, so no trial scores contradict anything yet. The nearest frozen miss is E-0170's: it predicted quad would gain +1 to +5 pp on MATH, and it gained +16.29. It made no ZebraLogic forecast.

**What goes wrong first.** Quad and iid fix the same thing: fewer 16,384-token cap hits on both tasks. They also break the same thing: answers on ZebraLogic that finish but are wrong. Of quad's ZebraLogic errors, 107 come from cells that nearest DB7 got right (`rows170`). MATH is barely touched: finished-wrong rises only +1.45 pp. The two harms rank the arms in opposite orders:
- Caps removed (`E-0170-fin`): MATH quad 17.74 > iid 13.06; ZebraLogic quad 12.36 > iid 8.79. Replay error at write 511 ranks them the same way: rtn (nearest rounding) .568, iid .427, quad .402.
- Extra wrong finishes on ZebraLogic: iid +12.54 pp (8.79 + 3.75) is worse than quad +10.07.
- Per cap removed, that is 1.43 wrong finishes for iid against 0.81 for quad.

So one "more noise lets the trajectory escape" setting cannot explain both effects. The rescue follows late error and the damage follows something else. Total early error does not explain quad's damage either. At write 63 quad (.3178) almost equals rtn (.3155), yet quad is worse in 58% of heads (`p1.md` item 1). The damage must sit in a subset of heads.

The quantity every attempt chooses is the rounding offset of each element at each write (plus the head widths). Since S2 fixes the widths, what is left open is when an element gets re-encoded and what the decoder does at the clip edge.

---

**C1: dither makes re-encoding unchanged content add noise every step (generation loss).** Every decode step re-encodes the whole 2-bit tile (`t` counts encodes, one per decode step, `p1.md` §2). Between steps, most of a GDN head only decays: it becomes `a·S`, where `a` is the head's per-token retention, and the delta rule changes one rank-1 direction. The scale `s` is refit each step, so the decayed part has the same normalized value `y` as before.

- Nearest rounding is then idempotent: the same code comes back with zero new error. Prompt bindings held in slow heads stay frozen.
- Subtractive dither re-quantizes the stored `z − 2d_{t−1}` with a fresh phase `d_t`. Each step adds error uniform on [−1, 1]·s whether or not anything changed.
- This is tandem-coding generation loss, where each coding stage adds its own distortion units ([ITU-T G.113](https://www.itu.int/rec/T-REC-G.113)). Conditionally unbiased stochastic rounding, as in Lost in Rounding, does not have this problem: a value already on the grid maps to itself ([Croci et al. 2022](https://royalsocietypublishing.org/doi/10.1098/rsos.211631)).

The extra variance of unchanged content after many steps is:

  `V_extra = (s²/3) / (1 − a²)`

with `s` the step scale and `a` the per-token retention. It is zero for nearest. At a = 0.99 it is 16.8 s², against a signal variance of at most 9 s² in [−3, 3], so slow heads lose what they stored from the prompt.

- **Predicts:** at t = 511, the 37% of width-2 heads where quad is worse (about 182 of 491) are the high-retention heads. Their quad-minus-rtn excess grows from t = 63 to 511, while fast heads saturate. *Refuted by* per-head errors in `E-0170/results/p1/ref/ref_a.json` joined with the gate statistics: no enrichment in high `a`, or a flat excess.
- **Rival:** C2 predicts the damage does not depend on `a`.
- **Explains:** the 12 two-house ZebraLogic cases (e.g. `zebra|e169-2x2-1`, `-23`, `-30`). A swapped house assignment is the signature of a corrupted binding between a clue and an entity, which was read once in the prompt and held over thousands of re-encodes.
  - It also explains iid > quad damage: iid's early excess is +15% at write 63 against +0.7% for quad (measured).
  - It explains MATH's small damage, because reasoning keeps restating its numbers in recent context. That part is a guess.
- **Leaves unexplained:** why 17 DB7-capped cells became wrong, and why quad's late error stays below rtn's.
- **Share:** most of the 9.80 pp of ZebraLogic correct-to-wrong (**guess**). The mechanism itself is **derived**.

**C2: the clip edge shrinks the largest entries on every re-encode.** The decoder computes `x = s·clamp(z − 2d, −3, 3)`.
- At y = 3, d ∈ [0, ½) gives z = 3 and decodes to 3 − 2d, with mean 2.5.
- d ∈ [−½, 0) decodes to 3 after the clamp.

The expected decode is 2.75: a bias of −0.25·s, or −8.3% of the peak, on every re-encode of a saturated element. Nearest returns exactly 3. Dithered quantizers keep their unbiased-noise property only without overload ([Gray & Stockham 1993](https://ieeexplore.ieee.org/document/256489)). Because the scale is refit each step, the shrink acts as extra decay on exactly the entries that carry the dominant key–value contrast. Each head loses its sharpest bindings and its readout flattens toward the average. That turns a correct choice into a confident wrong one, not into a cap.

- **Predicts:** in replay, the mean signed error `E[(x̂ − x)·sign x]` on |y| ≥ 2.5 elements is about −0.25 s per encode for both dither arms and about 0 for rtn. The per-head maximum |S| for quad falls below rtn's, independent of `a`. *Refuted by* a signed error at the edge below 0.05 s in the replay tensors (`dith170.py` re-run on `cap_a`).
- **Rival:** C1 predicts zero signed bias, with damage only as variance in slow heads.
- **Explains:** wrong finishes rather than caps; both dither arms damaging ZebraLogic.
- **Leaves unexplained:** iid > quad damage, since the clamp is identical in both, and the 58% of heads worse at t = 63.
- **Share:** at most the part of 9.80 pp that C1 does not take (**guess**). The bias value is **derived**.

**Ruled out by the records:**
- A fixed common pattern from quad's seedless phase: iid is seeded and hurts more.
- A single noise-induced escape mechanism: the opposite orderings above refute it.

```causes
causes:
- {id: C1, mechanism: "Every decode step re-encodes the whole 2-bit tile. Nearest with a refit scale is idempotent on the decayed, unchanged part, so prompt bindings in slow heads stay frozen. Subtractive dither re-quantizes the stored z-2d with a fresh phase and adds U[-1,1]*s of error every step, accumulating to (s^2/3)/(1-a^2) in high-retention heads. Clue-entity bindings blur and the model finishes with swapped assignments.", predicts: "The ~182/491 heads where quad beats rtn's error less at t=511 (37%) are the high-retention heads, and their excess grows from t=63 to 511; extra variance 16.8 s^2 at a=0.99 against signal <=9 s^2 (E-0170 p1 ref arrays + gate values)", rival_predicts: "damage independent of retention a; a signed shrink of saturated entries instead", refuted_by: "per-head quad-rtn error in E-0170/results/p1/ref/ref_a.json shows no enrichment in high-a heads or a flat excess over t", share: "most of the 9.80 pp ZebraLogic correct-to-wrong (guess); mechanism derived"}
- {id: C2, mechanism: "The decoder clamp(z-2d,-3,3) at the clip edge gives mean 2.75 for y=3, a -0.25 s inward bias on every re-encode of saturated entries; nearest returns 3. With per-step scale refit this acts as extra decay on the largest entries, which hold the dominant key-value contrast, so readouts flatten into confident wrong choices.", predicts: "Signed edge error about -0.25 s per encode for quad and iid and about 0 for rtn; per-head max|S| under quad below rtn, independent of a (replay on cap_a)", rival_predicts: "zero signed bias; damage as variance concentrated in slow heads", refuted_by: "replay signed error on |y|>=2.5 elements under 0.05 s in magnitude", share: "remainder of the 9.80 pp not taken by C1 (guess); bias value derived"}
```
