# Value gate: batch 261208-1019-avJo (K1, K2)

Neither candidate passes. I park both. Each asks a real question, but each test lacks the rival arm that would decide it. Each also depends on facts that need data: the hybrid inference stack is still unverified (E-0045 is at `smoke_pending`), and the effect sizes may not be measurable at the planned sample sizes.

## K1: do the recurrent query-building blocks cause wrong-record retrieval that NLL-based allocators misprice?

**Nearest published results**
- **arXiv:2611.01909:** transplanting the Address block's final-position output "redirected retrieval to the donor value in 0.97–0.99 of cases." The same paper also says: "Removing the designated Address block from Qwen3.5-9B left accuracy at 1.00 on two templates … Larger models distributed query construction across successive blocks." So the causal role of the query-building block is already published. Graded quantization error is the dose-response version of that result.
- **arXiv:2612.02307:** when the compressed recurrence also processes the question, the first answer token changes on 478/4,000 and 1,107/4,000 prompts. That already gives the direction of prediction (iii), the question-placement effect.
- **arXiv:2611.38968:** "retrieval is bounded by the KV cache." In the map, the state is quantized once after prefill. The question therefore never passes through a quantized state, which explains the NIAH null without the candidate's "single needle has no competing record" argument. The placement factor does separate these two explanations, which is to its credit.

**Nearest internal records**
- C-0043 ("compressed keys collide", parked, rejected as incremental at the 12-07 gate).
- C-0110 and C-0118 (E-0029): splices are 9.0% of lookup failures.
- E-0022: only 5.8% of failed json_kv outputs equal another record's value.
- In the Transformer, wrong-record errors are therefore a minority failure class. No internal claim covers hybrid architectures; every "hybrid" hit in the graveyard is a knapsack/s0le part-swap hybrid. The recurrent query-construction mechanism is new, so this is not a MERGE.

**Strongest case against**
1. **Weak rival (`strawman-rival` / `wording-only` risk).** The candidate prices error by excess NLL on 256 unlabeled decode tokens. That is the fidelity-to-FP16-on-prose reading that T-1 and CHARTER §6 already say misprices decisions, so a ≥3× per-nat ratio is predicted before any hybrid mechanism comes in.
   - The rival that decides the question is loss sensitivity measured on the answer tokens of synthetic multi-record lookup prompts. That is benchmark-free and allowed by the charter.
   - The candidate's own consequence ("synthetic record-discrimination of the reader under block perturbation") is exactly that measurement. If answer-token NLL prices the Address chain correctly, the "separate retrieval-identity term" reduces to a choice of calibration corpus, which is a `knob`.
   - The question is only strong if the ratio stays above 1 per nat of answer-token NLL. That would mean identity errors are invisible to loss even on the retrieval prompts themselves.
2. **The Address arm does not isolate query construction.** The Address block's weights process every token, including the records' keys, which feed later attention KV. So weight error in arm A perturbs the key side too. Only the state-only placement factor isolates the query; the weight-quantized arms need a key-side control.
3. **The arms cannot be matched as written.** "The same bits in an equal number of layers" cannot also land within ±10% of the same excess NLL. One of the two must vary, and that should be stated.
4. **The ratio can be met with nothing to show.** If arm B produces about 0 wrong-record answers, the A/B ratio and its lower bound >1.5 are met trivially. A rate-difference-per-nat estimand would avoid this.
5. **The Address chain may not localize.** 2611.01909 reports that query construction is spread across blocks at scale and that removal had no effect on 9B. Whether Qwen3.5-4B has a localizable chain needs data.

**If it wins:** quantization error in a hybrid's recurrent query-building blocks causes wrong-record answers at a rate that even retrieval-calibrated loss does not reveal. That would overturn "retrieval is bounded by KV" for allocation.
**If it loses (KILL-2):** 2611.38968 extends to competing records.
- Both outcomes change what a hybrid allocator should price.
- This is a moderate question in a newly opened thesis (T-4), not a strong one: retrieval-critical components being mispriced is established for Transformers (retrieval heads), and the causal block is already published.

**Can the test decide?** With ~1,000 prompts the precision is adequate if the wrong-record base rates are non-trivial. Three things need data:
- whether the chain localizes in Qwen3.5-4B;
- whether BF16 and arm B produce enough wrong-record events on 64–128 records with shared 8-character prefixes;
- whether the hybrid stack runs (E-0045, transformers 5.x for GDN, is still at smoke stage).

**Verdict: PARK.** Before testing, add the answer-token-NLL rival and the key-side control, and fix how the arms are matched.

## K2: does a count of lost and reversed state updates rank state-bit allocations better than GGA?

**Nearest published results**
- **arXiv:2610.15709:** bounded directional rounding raises per-step error yet improves quality, because errors are coherent across steps when small updates are lost. The map lists as open: "no allocation score derived from direction."
- **arXiv:2610.39931 (GGA), from the HTML version, Eq. 7–8:** the residual is $\Delta S = Q_b(S^{FP}_{u,t}) - S^{FP}_{u,t}$ on snapshots from "an unquantized calibration trajectory." The cost is $\|G \odot \Delta S\|_F^2$, described as "diagonal sensitivity weighting"; residual and gradient signs do not affect it. So GGA ignores both the direction of the error and its accumulation over a quantized trajectory with writeback.

**Nearest internal records:** none on hybrid architectures or state bits, and no graveyard entry applies.

**Strongest case against**
1. **Two effects are confounded, and the decisive rival is missing (`strawman-rival` for the root question).** GGA is a snapshot score, so lost updates, which build up over the trajectory, are invisible to it by construction. A direction-count win over GGA would show that trajectory accumulation matters. It would not show that direction rather than magnitude matters.
   - The rival that decides the root question is a trajectory-magnitude score: the accumulated deviation of the quantized-writeback trajectory from FP, times the future-loss gradient. 2609.30950's observability-Gramian weighting and 2611.38968's error-feedback results point the same way.
   - Without that arm, the claim that every magnitude-based allocator uses the wrong score cannot be settled. A win would only show that GGA's snapshot residual is too crude.
2. **The mechanism check repeats a published result (`remeasure`).** "Reversal removal beats magnitude reduction at fixed per-step magnitude" is what 2610.15709 already reports for bounded directional rounding. The check only adds information if magnitude is fixed along the trajectory.
3. **The state is only partly covered.** Under round-to-nearest with a fixed scale and per-step requantization, a sign reversal needs the decay term or a changing scale. Reversals then depend on the scale policy, so the score is tied to one quantizer (cf. 2610.15139, where scale and state feed back on each other).
4. **The precision claim is optimistic.** For paired binary items, SE ≈ √(d/n), where d is the share of items on which the two allocations disagree. At 4 bits, where allocators differ by about 20 pp, d is plausibly ≥0.15. That gives a 95% half-width of about ±2.4 pp at n = 1,000, not ±1.5. A 2 pp threshold would then be undecidable. The disagreement rate needs a pilot.
5. **The GGA reimplementation must be validated.** It is the strongest comparator, so it should reproduce something close to the paper's allocation-only gain over STEPQuant on 4B. Otherwise the comparison fails the "matched strongest method" rule.

**If it wins**, with the trajectory-magnitude arm added: state-quantization damage is set by the direction of coherent update loss, not by error magnitude, even after accounting for accumulation. Every state allocator would change its score. That is a moderate result for a sub-area, and it feeds the joint W+KV+state search.
**If it loses:** the gradient-weighted magnitude score is sufficient, and state allocation can be held fixed in the joint search. That is also useful.

**Verdict: PARK.** Before testing, add the trajectory-magnitude × gradient arm, pilot the disagreement rate, and validate the GGA replica.

```gate
gate:
- {id: "K1", verdict: PARK, class: moderate, pattern: "strawman-rival", parent: "", nearest: "arXiv:2611.01909 (transplant redirects retrieval 0.97-0.99; 9B removal no effect, query construction distributed); arXiv:2612.02307 (question through compressed recurrence flips first token 478/4000); arXiv:2611.38968 (state quantized after prefill: NIAH null explained by placement); C-0043, C-0110/C-0118 (E-0029 splices 9.0%), E-0022 (5.8% other-record values)", reason: "New mechanism (recurrent query construction) in an empty internal area, but the rival is prose excess NLL, which T-1 already says misprices decisions; the decisive rival is answer-token NLL on synthetic multi-record lookup (benchmark-free), without which a win reduces to a calibration-corpus knob. Weight quantization of the Address block also perturbs the key side, the 'same bits' and 'matched NLL' conditions conflict, and the A/B ratio is degenerate if B has about 0 events. Needs data on: a localizable Address chain in Qwen3.5-4B (2611.01909 says query construction is distributed at scale), non-trivial wrong-record base rates, and a working hybrid stack (E-0045 smoke_pending).", contribution: "Quantization error in a hybrid's recurrent query-building blocks causes wrong-record retrieval at a rate that even retrieval-calibrated loss does not reveal, so 'retrieval is bounded by the KV cache' fails for allocation and hybrid allocators need a record-identity term."}
- {id: "K2", verdict: PARK, class: moderate, pattern: "strawman-rival", parent: "", nearest: "arXiv:2610.15709 (bounded directional rounding: higher per-step error, better quality; no allocation score derived); arXiv:2610.39931 GGA Eq.7-8 (snapshot residual on an unquantized trajectory, coordinatewise squared gradient weighting, sign-blind); arXiv:2609.30950 (persistence-weighted distortion); no internal claim", reason: "GGA's residual is a one-shot rounding error on FP snapshots, so a direction-count win confounds direction with trajectory accumulation; the decisive rival (accumulated quantized-writeback deviation x future-loss gradient) is missing, so the root question (direction vs magnitude) cannot be decided. The per-head intervention re-measures 2610.15709 unless magnitude is fixed along the trajectory. The +-1.5 pp precision assumes a low disagreement rate between allocations; at 4 bits it is plausibly >=0.15, giving about +-2.4 pp, so the 2 pp threshold may be undecidable. Needs data on: the disagreement rate (pilot), a GGA replica that reproduces the paper's allocation-only gain, and the hybrid stack (E-0045).", contribution: "Recurrent-state quantization damage is set by the direction of coherently lost or reversed updates rather than by error magnitude, even after accounting for accumulation, so state-bit allocators should score heads by update-direction preservation instead of gradient-weighted residual magnitude."}
```
