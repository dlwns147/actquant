# Value gate: batch 261209-1950-pi-statemodel2-k7iI (one candidate, K1)

**Bottom line: K1 is PARKed, class moderate.** The question is new and worth having, but H2 as written cannot be won, and H1 may not be able to decide anything.

## K1: second-order, loss-weighted error model of quantized GDN state versus GGA+PW

### The case against it

**1. H2 has no room to win at the registered budget (checked in our records).**
- In E-0067 (dev, Qwen3.5-4B, GSM8K, 8K cap), GGA+PW-RTN at 5.78 b scored **0.80**. BF16 scored about **0.77**, and PACE48 at 6.44 b equalled BF16.
- So at GGA+PW's bytes there is nothing left between it and full precision. "+3 points over GGA+PW at equal bytes" means beating BF16. The best any error model can do is reach full precision, so a win at 5.78 b would be noise.
- The published methods agree. STEPQuant at 6.36 effective bits scores 80.59 against 80.60 for FP32 on Qwen long reasoning.
- **State precision at about 6 b is already solved by codec design.** The open regime is ≤ 4–5 b. That is also where the error model's linearization is most likely to break: 2610.15139 reports scale-state norm explosion, and E-0057 found 96–100% malformed answers at 4 b writeback.

**2. H1 may only test noise.** Exchanges where the full and diagonal scores disagree in sign will mostly be ones where both predict small effects. Allocation-only effects on this model are already tiny:
- E-0049: GGA versus uniform at equal bytes moved trace NLL by +0.007 nats; no-pivot GGA moved it by −0.009.
- A single head swapping codec or width will usually change future loss by far less, and the test uses only 32 held-out traces.
- If the measured change in disputed exchanges sits inside the paired noise, both scores come out near 50% and the result is the rival's prediction whatever the truth.
- The ≥70% sign criterion needs to be restricted to exchanges whose measured |ΔL| is resolvable, or replaced by a magnitude-weighted criterion.

**3. The rival is too weak.**
- The candidate says GGA keeps the loss gradient but sums (g_t^T e_t)². That is not what GGA does. Its cost (Eq. 8) is ‖G^wb ⊙ ΔS‖²_F: elementwise and diagonal over both coordinates and time. Persistence enters only through the adjoint. So "full minus GGA" mixes three effects: cross-coordinate terms, cross-time terms, and bias.
- Our own records already have a cheap per-head rule that GGA lacks. In E-0067, PW's error reduction tracked short time-constant heads (Spearman over heads −0.89). STEPQuant allocates by lifetime L_u.
- The rival that stands for "you only need persistence, not covariance" is therefore **GGA plus a lifetime/τ rule for which heads get PW**, not GGA alone. If the full model only beats GGA, the "coherence" terms may just be a proxy for τ. That would be association read as mechanism.

**4. Two of the three new terms depend on C-0155.** The rounding-bias and scale-state-feedback terms are C-0155's mechanism, and its feasibility check (E-0072) is still running. The candidate's distinct contribution is the cross-time autocovariance term plus its use as a codec/width allocator.

**5. Graveyard parent G-0165 has to be met.** Its revive condition is a direction-preserving allocation, at GGA's bytes and keeping GGA's gradient weighting, that beats GGA by ≥2 pp. The erasure-bias term is the "lost update" mechanism in a new form. So K1 is a legitimate revival route, but only if H2 is measured at a budget where 2–3 pp is actually available.

### Novelty check

- **GGA (2610.39931):** diagonal, no bias, no cross-time correlation. Appendix A puts quantization feedback "outside the assumptions."
- **STEPQuant (2609.38169):** error recursion E_t = A_t E_{t−1} + ε_t with lifetime weighting. No bias, covariance or loss weighting.
- **Joint KV/state (2611.38968):** a steady-state bound that assumes fresh error at every step. Per-layer sensitivity did not follow half-life (Spearman −0.08 / +0.13). It mentions rounding idempotence only qualitatively and does no per-head allocation.
- **2610.15709 and LeapQuant:** say errors are "highly coherent across steps" and fix this with codecs, not with a pricing model.
- **2610.15139:** scale-state feedback, described qualitatively.

So the model is new as an allocator and predictor. The open question is real: does the coherence of rounding errors (bias, autocovariance, scale feedback) predict which heads need buffering, dither or more bits, beyond diagonal gradient pricing and lifetime rules? It is also the only candidate so far that could explain the Weyl sign flip between E-0064 and E-0067.

### What it would contribute

- **If it wins:** recurrent-state rounding errors are coherent in time and state-dependent through the scale. A loss-weighted model that prices this predicts per-head codec and width choice where diagonal gradient pricing (GGA) and lifetime rules (STEPQuant) fail, and buys accuracy at sub-5-bit state budgets.
- **If it loses** at a budget with real headroom, analytic refinement of the state allocator is retired in favour of codec design.

I rate it moderate, not strong: the value depends on whether a budget exists where allocation still matters.

### What would unpark it

1. **Headroom (the one fact this PARK waits on):** run GGA without PW at about 4.25 b, and GGA+PW with a 3-bit base (about 4.5–5 b), against BF16 on 100 GSM8K dev items at 8K. Cost is about 3 GPU-h.
   - If GGA+PW at some budget ≤ 5 b falls ≥ 0.08 below BF16, rerun K1 at that budget.
   - If the gap stays < 0.05 at every budget ≥ 4 b, REJECT: a state allocator has nothing left to buy.
2. **H1 needs two revisions:**
   - Score sign accuracy only on exchanges whose measured |ΔL| exceeds paired noise, or use a magnitude-weighted criterion.
   - Add the GGA+τ-rule rival.
3. If E-0072 refutes C-0155, the bias and feedback terms come out and the candidate shrinks to the autocovariance term alone.

```gate
gate:
- {id: "K1", verdict: PARK, class: moderate, pattern: "strawman-rival", parent: "", missing: "Fact: is there a state budget <=5 b where GGA+PW (or GGA alone) is >=0.08 below BF16 on Qwen3.5-4B reasoning (at 5.78 b E-0067 dev has GGA+PW .80 vs BF16 ~.77, PACE48 = BF16, so H2 as registered cannot be won). Cheapest measurement: GGA@~4.25 no-PW and GGA@3-base+PW vs BF16 on 100 GSM8K dev items at 8K (~3 GPU-h). If gap >=0.08 at some budget -> re-register K1 at that budget, with H1 restricted to noise-resolvable exchanges and a GGA+tau-rule rival; if gap <0.05 at every budget >=4 b -> REJECT (allocation has nothing to buy; state precision is a codec problem).", searched: "2026-12-09; 'recurrent state quantization error propagation analytic model rounding bias temporal correlation GatedDeltaNet bit allocation'; read GGA 2610.39931 Sec 4.2.2 / App A-B, STEPQuant 2609.38169 Sec 2-4, Joint KV+state 2611.38968 Sec 4.2/7, 2610.15709 abstract, 2610.15139 abstract; grep claims/outcomes/graveyard: GGA, PACE, PW, C-0155, G-0165, E-0049/50/64/67", nearest: "GGA 2610.39931 Eq. 8: C = (1/2N) sum_t ||G^wb ⊙ ΔS||_F^2, 'diagonal sensitivity weighting on the reference trajectory'; App A: quantization feedback outside assumptions. STEPQuant Eq. 5-8: E_t = A_t E_{t-1} + eps_t, lifetime weight L_u, no bias/covariance. 2611.38968 Prop 1 steady-state bound, fresh error per step, half-life does not predict layer sensitivity. Internal: C-0155 hypothesized (E-0072 feasibility running); G-0165 (revive_if: direction/bias-aware allocation at GGA bytes with gradient weighting beats GGA >=2 pp); E-0067 dev (GGA+PW .80 vs BF16 ~.77 at 8K; PW gain tracks short-tau heads, Spearman -.89); E-0049 (allocation-only effects <=0.009 nats).", shown: "Errors are coherent across steps (2610.15709, LeapQuant) and codecs that break the coherence (PW, PACE, windows, EF) close the gap at ~6 b (STEPQuant 6.36 b = FP32; PACE48 = BF16; GGA+PW 5.78 b >= BF16 on our dev). GGA is diagonal in coordinates and time; no published allocator prices bias, autocovariance or scale feedback.", open: "Whether a loss-weighted model with bias + cross-time autocovariance + scale-feedback gain predicts per-head codec/width exchanges (sign of held-out future-loss change on noise-resolvable exchanges) better than GGA AND a GGA+lifetime/tau rule, and whether its pick beats GGA+PW by >=3 pp at a sub-5-b budget where GGA+PW is >=0.08 below BF16.", reason: "Novel component and a real theoretical question, but H2 is registered at 5.78 b where E-0067 dev shows no headroom over GGA+PW (it scored above BF16), so +3 pts requires beating full precision; H1's disputed exchanges are selected where effects are small (allocation-only effects <=0.009 nats total, E-0049) and may sit inside paired noise, making ~50/50 the rival's prediction regardless; GGA-only is a weak rival because a per-head tau/lifetime rule already tracks PW's gain (Spearman -.89). Two of three new terms depend on C-0155 (E-0072 running). Also, GGA's cost is elementwise ||G ⊙ ΔS||^2, not sum (g^T e)^2 as the candidate states, so the full-minus-GGA contrast mixes cross-coordinate, cross-time and bias terms; an ablation per term is needed to name the mechanism.", contribution: "Recurrent-state rounding errors are coherent in time and state-dependent through the scale; a loss-weighted model that prices their bias, autocovariance and scale feedback predicts per-head codec and width choice where diagonal gradient pricing (GGA) and lifetime rules (STEPQuant) fail, and buys accuracy at sub-5-bit state budgets."}
```

No searches block: every paper I read is already in `knowledge/literature/refs.jsonl` (2610.39931, 2609.38169, 2611.38968, 2610.15709, 2610.15139).

Sources:
- [GGA / Pure-Write: arXiv 2610.39931](https://arxiv.org/html/2610.39931)
- [STEPQuant: arXiv 2609.38169](https://arxiv.org/html/2609.38169)
- [Joint KV-Cache and Recurrent-State Quantization: arXiv 2611.38968](https://arxiv.org/html/2611.38968)
- [Preserving Updates: arXiv 2610.15709](https://arxiv.org/abs/2610.15709)
- [Scale-State Feedback: arXiv 2610.15139](https://arxiv.org/abs/2610.15139)
- [LeapQuant: arXiv 2609.38166](https://arxiv.org/abs/2609.38166)
- [PACE: arXiv 2610.29545](https://arxiv.org/html/2610.29545)
- [Why Gated DeltaNet Survives 4-Bit Quantization: arXiv 2609.04098](https://arxiv.org/pdf/2609.04098)
