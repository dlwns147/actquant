# Value gate: batch 261209-1940-pi-statemodel-WeNd (1 candidate)

## K1: an analytic propagation model of quantized GDN state error (bias, correlated rounding, write-through into KV) used as the per-head bit and codec allocator

**Verdict: REJECT as written. Class: moderate.**

### Novelty check

The nearest paper already covers two of the three terms. arXiv:2609.30950 (the Gramian paper) is the nearest published work.
- Its Sec. 2 propagates errors through the transitions F_t = (I − k_t a_tᵀ)D_t. It uses only the diagonal of the Gramian and assumes noise that is zero-mean and uncorrelated across rows and across write-backs.
- That same section has a paragraph titled "Correlated rounding errors". It says deterministic rounding "can suppress updates below half a quantization step". It reports lag-one error correlations up to 0.23 at 3–5 bits and readout error 0.17–2.4× the independent-noise value. The authors call their own model "a decoding heuristic".
- So K1's terms (i), dropped small updates, and (ii), correlated rounding, are a limitation the authors published and partly measured themselves, not something they overlooked.

Other published work:
- **LoReS** (arXiv:2611.01864, Sec. 4.3, Prop. 3): under round-to-nearest, error cross-terms between time steps reinforce each other; under stochastic rounding they vanish in expectation. Fig. 3(d) measures this directly. Its allocation ranks heads by decay only and never checks per-head predictions against measurements.
- **STEPQuant** (arXiv:2609.38169, Sec. 3.1): propagates error through the full transition matrix A_t = (I − β k kᵀ)D_t. It does not model the statistics of the rounding error (no bias, no temporal correlation) and does not model effects on attention or KV.
- **PACE** (arXiv:2610.29545) gives a closed-form steady-state error per head for its buffered codec.

What is still open: no paper models the error covariance per rounding rule (RTN, Weyl, stochastic) combined with full transport, or uses such a model to choose a codec per head.

Internal records: K1 is the union of three open internal questions plus an allocation layer.
- Term (i), dropped small updates: **C-0155** (bias combined with scale-state feedback; E-0072 running).
- Term (ii), Weyl vs RTN: **C-0151 / C-0153** (E-0064 HOLD, R = 0.80 [0.63, 1.01]; C-0153 parked).
- Term (iii), write-through into KV: **C-0154** (E-0070 running).
- The allocation step runs into **G-0165 / C-0146**: E-0050 found DIR4 − GGA4 = −14 pp [−18, −10]. Its revival condition is an allocation that matches GGA's byte budget **and** its per-head gradient weighting.

### The case against it

1. **H1 is close to guaranteed, so it tests little.** If Cov(e_s, e_t) and the transitions are measured from the same teacher-forced pass, then predicting the measured readout error is almost an identity. Under teacher forcing the transport is linear given exogenous inputs, and the Gramian paper says the remaining gap is cross-layer. The direction of "correlation-aware beats independent-noise for RTN" is already in the Gramian paper's own simulation (0.17–2.4×) and in LoReS Prop. 3. The "closed form from update magnitude relative to Δ" would only be a real prediction if Δ were exogenous, and it is not (point 2). Pattern: `cannot-fail` for H1.

2. **The model leaves out the mechanism the project thinks governs the regime of interest.** C-0155 and arXiv:2610.15139 say that below 8 bits a dynamic per-token scale feeds back on the state. Δ then depends on S_t, so the "erasure below Δ/2" term has no fixed-Δ closed form. That is exactly where H1's 4.75-bit Weyl prediction sits. The model would need to treat Δ as part of the state, and K1 does not.

3. **The damage that decides accuracy is not readout error.** E-0064 found nearly all errors are unfinished thinking at the cap: state quantization changes when the model stops, not its arithmetic. arXiv:2611.12127 independently reports that round-to-nearest makes GDN models more verbose. A teacher-forced, per-head, local readout L2 cannot see this free-running drift. A perfect H1 therefore says nothing about whether H2 will hold.

4. **H2 repeats a known loss and uses a weak comparator.**
   - **Known loss:** water-filling on predicted readout error has no weighting by loss sensitivity. G-0165 is our audited result that an allocator without GGA's gradient weighting loses by 14 pp. The records already predict that H2 loses, and when it does the candidate would read that as "analytic transport fails", which is the wrong conclusion. It would actually show that loss weighting is missing.
   - **Weak comparator:** the win row compares against GGA@44 with RTN, while the model's pick may also choose codecs. E-0067 already shows the PW buffer alone gives +0.15 over GGA-RTN (19 items vs 4). A +4-point win over GGA-RTN could come entirely from the known PW gain. The strongest existing method at equal bytes is GGA+PW (or PACE48), and K1 lists it only as a "further comparator". Pattern: `strawman-rival`.

5. **The "explains today's observations" claim is post hoc.** Weyl-at-8-bits is a HOLD whose interval reaches 1.01. The 4.75-bit Weyl observation and ρ = −0.89 are feasibility dev numbers from E-0067, not results. Fitting three dev observations is not a prediction.

### What it would contribute

- **If it won:** "A rounding-rule-aware transport model of GDN state error predicts per-head damage and codec choice, and allocations from it beat gradient-calibrated allocation at equal bytes." That would interest a main-venue reviewer, but only against GGA+PW / PACE and only if the model adds something beyond gradient weighting.
- **If it lost:** as designed it would not retire analytic allocation. It would repeat G-0165.

### Can the test decide?

Partly. Per-head, one-at-a-time readout tests are feasible, but H1 cannot fail. For H2, with roughly 40 discordant items out of 300, the paired SE is about 0.021. A +4-point win criterion with lower 95% > 0 is therefore borderline, and against the strongest comparator the effect left to detect is smaller still.

### What would pass

One registered contrast, run at equal bytes on free-running thinking accuracy:
- (gradient sensitivity × the model's rule-specific transported error, with the state-dependent Δ modelled)
- versus (gradient sensitivity × independent-noise Gramian error)
- with GGA+PW as the bar.

Before that, check one fact from the E-0067 per-head data: does the best codec actually differ across heads at a fixed width? If one codec wins everywhere, per-head codec choice collapses to picking a single global codec, and the model has nothing to allocate.

```gate
gate:
- {id: "K1", verdict: REJECT, class: moderate, pattern: "cannot-fail (H1); strawman-rival (H2)", parent: "C-0155 (bias x scale feedback, E-0072 running); C-0151/C-0153 (Weyl vs RTN/buffered, E-0064 HOLD); C-0154 (write-through, E-0070 running); G-0165 (non-gradient state allocator lost to GGA by 14 pp)", missing: "", searched: "2026-12-09; 'recurrent state quantization correlated rounding error stochastic rounding analytic model gated delta rule bit allocation 2026' (extended); 'deadband effect rounding small updates linear attention SSM state quantization stochastic rounding error accumulation'; read arXiv:2609.30950 html Sec.2, arXiv:2611.01864 html Sec.4.2-4.3, arXiv:2609.38169 html Sec.3.1-3.2; grep graveyard/outcomes/claims for C-0146/C-0151/C-0153/C-0155, GGA, PACE, Weyl", nearest: "arXiv:2609.30950 Sec.2 'Correlated rounding errors' (deterministic rounding suppresses sub-half-step updates; lag-1 corr up to 0.23 at 3-5 b; readout 0.17-2.4x the independent value; Prop.1 called 'a decoding heuristic'); arXiv:2611.01864 Prop.3 + Fig.3(d) (RTN cross-terms reinforce, SR cancels; decay-only allocation); arXiv:2609.38169 Sec.3.1 (full A_t transport, no error statistics); internal G-0165/E-0050 kill, E-0064 HOLD (failures = termination at cap), E-0067 dev (PW +.15 over GGA-RTN)", shown: "RTN error is temporally correlated and suppresses small updates, so the independent-noise Gramian misestimates readout error 0.17-2.4x; SR removes the cross-term in expectation; full delta-rule transport is published; a state allocator without gradient weighting loses to GGA at equal bytes (-14 pp); the PW buffer alone gives +.15 over GGA-RTN", open: "whether rule-specific error covariance with state-dependent Delta, multiplied by gradient sensitivity, picks per-head width and codec better than GGA+PW / PACE48 at equal bytes on free-running thinking accuracy, and whether the best codec differs across heads at all", reason: "H1 is near-tautological (Cov and transitions measured on the same teacher-forced pass) and its direction is already in 2609.30950's simulation and LoReS Prop.3; the model drops the scale-state feedback (C-0155) that rules the sub-8-bit regime; teacher-forced readout error cannot see the termination/verbosity failure that decides accuracy (E-0064, 2611.12127); H2 lacks loss weighting, so G-0165 predicts a loss it would misread, and it beats GGA-RTN rather than GGA+PW, so the known PW gain could produce the win", contribution: "Win: a rounding-rule-aware transport model of GDN state error predicts per-head damage and codec choice, and allocations from it beat gradient-calibrated allocation at equal bytes. Loss, as designed: nothing new (repeats G-0165)."}
```

No `searches` block: every paper I read (arXiv:2609.30950, 2611.01864, 2609.38169, and those the searches returned) is already in `knowledge/literature/refs.jsonl`.

Sources:
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv:2609.30950)](https://arxiv.org/html/2609.30950v1)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv:2611.01864)](https://arxiv.org/html/2611.01864)
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/html/2609.38169)
- [PACE (arXiv:2610.29545)](https://arxiv.org/html/2610.29545)
- [Lost in Rounding (arXiv:2611.12127)](https://arxiv.org/pdf/2611.12127)
- [When Dynamic Scaling Fails: scale-state feedback (arXiv:2610.15139)](https://arxiv.org/pdf/2610.15139)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
- [Low-Discrepancy Dither for Quantized Recurrent State Caches (arXiv:2609.39185)](https://arxiv.org/pdf/2609.39185)
- [ReplaySSM (arXiv:2610.13778)](https://arxiv.org/pdf/2610.13778)
- [Why Gated DeltaNet Survives 4-Bit Quantization (arXiv:2609.04098)](https://arxiv.org/pdf/2609.04098)
