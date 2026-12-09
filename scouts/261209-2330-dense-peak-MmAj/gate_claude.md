## K1: PARK, class moderate

**Strongest case against**

1. **The outcome may have almost no headroom.** Our records point this way.
   - On 4B GSM8K, the FP cap rate is .23 at 8K (E-0067, dev) and BF16's is .18 at 16K (E-0066). The sets differ, so this is only indicative, but only about a fifth of full-precision runs unfinished at 8K appear to finish by 16K.
   - Progressive continues at KV2 after the shrink, so it can recover only part of that. A gain of .08 would be roughly a third of the ceiling.
   - Hard math adds more capped runs, and unfinished counts as wrong. A null would then mean "8K more tokens is too short", yet the kill row reads it as "completion explains the gain".

2. **Survivors are selected after treatment.**
   - KV2 lengthens runs. A KV2 run open at 8K may be an ordinary problem dragged out, while a KV4 run open at 8K is more likely a hard one.
   - Requiring both to be open does not equalize the prefixes, so `g` is not a clean effect of the schedule. The writer contrast inherits this. Only history at fixed text is randomized.

3. **The carrier arm is confounded on this model.**
   - Replaying tokens under KV4 or KV2 also writes different recurrent states, because GDN inputs depend on the attention reads. So "cache history" means KV rows plus FP32 state.
   - Neither result transfers to a dense cache, yet the kill drops dense PI-6. PM-KVQ itself was tested on dense models with 32K outputs.

4. **The carrier is underpowered.** With `g` near .08 and intervals of ±.06–.07, writer minus history will usually be unresolved. That is the only part PM-KVQ's account does not already cover.

5. **Two cited supports are weaker than stated.**
   - E-0073 ranks codecs that stay different throughout. Here both histories are read at KV2 after the shrink, so it says little about history.
   - In 2612.11997, GPTQ-W3's .19 against .49 must be read beside the dense reader's .54 against .59. Text matters there mainly to a compressed reader. The test is the paper's unselected-prefix experiment; its "writer–reader swap" is mentioned but not reported.

**Why it is not a REJECT**
- PM-KVQ Appendix C.8 gives response counts only. It has no accuracy by length and no progressive-versus-static ablation.
- 2608.01631 replays full-KV text through a KIVI-2bit cache and matches full KV (67.4 vs 67.4 on AIME24–26). That favors the text account, but only the post-`</think>` answer is generated and no trace is compressed-written.
- Whether damage sits in the text or the cache would change how KV quantizers for reasoning are designed.

**If run:** label history as "KV + state" or add a state-swap arm, and limit the kill to PI-7.

Sources: [PM-KVQ v2](https://arxiv.org/html/2505.18610v2), [Accuracy vs Evidence](https://arxiv.org/html/2608.01631), [Compression Breaks Long CoT](https://arxiv.org/html/2612.11997), [KVarN](https://arxiv.org/html/2606.03458v1), [BreadthKV](https://arxiv.org/html/2610.05685v1). All are already in `knowledge/literature`, so there is no searches block.

```gate
gate:
- {id: "K1", verdict: PARK, class: moderate, pattern: "", parent: "", missing: "Fact: the survivor ceiling = accuracy(KV4 throughout) minus accuracy(static KV2) at 16K on problems unfinished at 8K under both, plus the eligible rate. Cheapest measurement: split E-0068's stored 4B KV4 / KV2 thinking outputs by length at 8K (no GPU) for a first read; then the same two static arms on about 100 hard-math problems (no replay, no schedule). Decision if the ceiling is below .08 or the rate projects under 120 eligible of 450: REJECT, since progressive cannot reach its win bar and PI-7 reduces to completion before the shrink. Decision if the ceiling is at least .15 with enough eligible problems: run the 2x2, with history labelled KV+state (or a state-swap arm) and the kill limited to PI-7. In between: PI call on a longer cap.", searched: "2026-12-09; web: progressive KV quantization early precision survives shrink / text vs cache error; KV error accumulation, trajectory divergence, prefix swap; mid-generation precision switch and prefix handoff; PM-KVQ response-length ablation. Internal grep: PM-KVQ / progressive, KV2, E-0065 / 0066 / 0068, C-0152, replay / trajectory", nearest: "arXiv:2505.18610v2 App. C.8 + Table 12; arXiv:2608.01631 replay protocol + Table 3; arXiv:2612.11997 sec. 5 Table 5 (weights). Internal: PI-7 (batch 261209-1545-pi-pmkvq-Wlq, gates REJECT / PARK), C-0152 (parked), E-0066 / E-0068 (done)", shown: "PM-KVQ: 277/480 and 274/480 responses end under 16K and stay above Fbit; for longer ones it only asserts that the first 16K tokens use higher precision. 2608.01631: with full-KV-written text, a KIVI-2bit cache answers as well as full KV on AIME (67.4 vs 67.4), post-think answer only. E-0066 / E-0068: KV2 loss is near 0 without thinking and grows with length.", open: "Whether a higher-precision early phase still raises accuracy for traces that keep reasoning after the shrink, and whether the written text or the cache history carries it; no paper found crosses KV-compressed-written with high-precision-written traces or ablates progressive vs static at matched calibration.", reason: "Real belief at stake and not a duplicate of PI-7 (whose question is whether the schedule wins), but recorded cap rates (.23 at 8K, .18 at 16K, different sets) suggest few survivors ever finish, so a null could be a floor; survivors are selected after treatment; replayed history also changes recurrent state, so carrier and kill do not transfer to dense PI-6; the carrier contrast is underpowered at g near .08. Settle the ceiling first.", contribution: "If it wins: low-bit KV harms long reasoning through the steps it writes rather than the cache it later reads, so early precision buys lasting accuracy under a peak cap. If it loses: progressive KV precision helps only generations that finish before the cache shrinks, which removes the long-reasoning rationale on this hybrid."}
```
