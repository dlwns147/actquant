Both questions address the charter’s central hybrid allocation problem. Neither is a duplicate of E-0108. **K1 should be rejected for repair. K2 should be parked pending a reachability check.** K2 offers the stronger contribution because it derives a new allocation operation from the GDN transition itself.

## K1 — REJECT, moderate

The strongest case against K1 is that its proposed victory can leave the best existing serving policy unchanged.

The published [PM-KVQ §3.1](https://arxiv.org/pdf/2505.18610) starts with 16-bit KV and progressively reduces precision through 8, 4 and 2 bits. It also allocates precision across blocks. K1's 4→3→2 schedule over GGA+PW does not establish the performance of that method. More importantly, K1 omits progressive KV over a continuously FP32 running state. E-0078 establishes that this omission matters. On 120 hard MATH items with PACE48, progressive KV4→KV2 beat static KV2 by 10.8 points at the same KV peak. That experiment does not establish the gain with FP32 state, but it invalidates treating static KV2 as the strongest representative of continuous FP32 protection.

There is a second serious rival. [LoReS, Appendix G, Table 20](https://arxiv.org/pdf/2611.01864) reports Qwen3.5 AIME accuracy of 79.5% with INT8 stochastic rounding, versus 54.0% with nearest rounding and 82.3% with FP32. [ReplaySSM §7.4](https://arxiv.org/pdf/2610.13778) reports shared FP8 checkpoints within benchmark noise of FP32. Neither result settles the 4B W4 joint contest, but both make a static higher-quality state codec a credible alternative to delaying GGA+PW.

A concrete counterexample is pooled accuracy of .76 for K1, .71 for A, .72 for B and .78 for progressive KV over uninterrupted FP32 state. With sufficiently positive paired lower bounds and uniform gains over A and B, the proposed WIN passes and adopts the losing recipe. The same problem arises if a feasible static INT8+SR policy scores .78.

The proposed byte arithmetic also changes the premise. Under the stated g128 format, KV3 costs 6.5 KiB/token and KV2 costs 4.5 KiB/token before the BF16 window. At 150 MiB, KV3+FP32 reaches about 15.6K total tokens after reserving the maximum window overhead. K1 predicts switching at 11.9K. At 100 MiB the corresponding figure is about 7.7K, against 6.2K proposed. These are codec projections. If the higher figures represent a different physical layout, that layout must be identified and consistently charged. The stated eligible fraction and effect calculation cannot currently be reconstructed.

E-0100 was an audited hold, and its GGA@44 comparison is distinct from the proposed 5.784-bit GGA+PW. E-0108 is running. Its cited bin results support testing a method, but they do not establish the effect of switching on the surviving trajectories.

A win against the repaired contest would justify changing active-state precision during generation. A loss could retire this particular whole-state switch. It could not retire time-varying state precision generally, especially given K2.

## K2 — PARK, strong

The strongest case against K2 is that the new allocation may have too few opportunities to improve on a single switch.

[Plane §3, Proposition 1](https://arxiv.org/pdf/2612.02307) already establishes the independent evolution of the fixed projected component and derives its basis from readout second moments. Its 4B result gives 7.21× persistent-state compression with a 0.04-point RULER loss and a 0.12-point LongBench loss at 4K prompt budgets. The new contribution is the progressive change in precision of individually preserved value directions as KV consumes the available memory. Plane does not test this operation.

The closest internal failure, G-0165/C-0146, concerns selecting state bits by counting lost or reversed updates. That rule lost 14 points to GGA in E-0050. K2 does not revive that score. E-0074 likewise shows that protecting slow heads alone can lose badly to GGA+PW. Neither finding settles the proposed within-head, time-dependent intervention.

The decisive feasibility check is stronger than counting unused MATH IDs or estimating discordance from 32 development items.

For the comparison with a whole-state switch, instantiate the same FP32 basis, arithmetic, sampler, KV codec and seed on both paths until the first different precision decision. Let \(F_i\) indicate that the common trajectory reaches that decision and that the single-switch comparator ultimately fails. Then

\[
\widehat{\Delta}_{\mathrm{partial-single}}
\leq \frac{\sum_i F_i}{n}.
\]

Items that finish before divergence cannot contribute, and an already-correct comparator cannot contribute a positive difference. At \(n=600\), at least **36 reachable comparator failures** are necessary for the proposed six-point WIN, even with perfect recovery and zero regressions.

This bound requires common-prefix equivalence. A dense FP32 implementation and a projected FP32 implementation need not generate identical samples in finite precision. The cheapest valid measurement therefore uses the candidate’s common-prefix execution path with all directions demoted together in the control. A conventional dense single-switch implementation remains an eligible serving comparator.

K2’s own byte model puts divergence near 11.6–11.8K total tokens. The E-0108 8–16K bin includes items that finish before that point. Its 19-point gap compares different state codecs, and the packet contains neither the required trajectories nor the single-switch failure counts. Consequently, the attainable gain cannot be inferred from that bin.

The proposed precision arithmetic is reasonable for the individual paired contrasts. At 600 items and discordance .30, the approximate two-sided 95% half-width is 4.4 points. The eight-arm generation projection of 6.24 GPU-hours is also arithmetically correct at the borrowed throughput. Neither establishes joint power or measured end-to-end cost. I would settle the reachable-failure ceiling before investing in the partial-precision kernel.

A win would establish that serving engines can allocate precision within a recurrent state as KV grows, improving accuracy beyond whole-state and KV-only policies at matched cost. A valid loss would retire the proposed nested readout-basis allocation at the specified 126 MiB tier, leaving other temporal allocation mechanisms open.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: moderate
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13. Reused 2026-12-13 'site:arxiv.org GDN delayed state quantization active state switch full precision low precision decode midway StateTier Qwen3.5', 'time-varying precision schedule recurrent state KV cache hybrid linear attention decode length adaptive bits', 'StateTier / SinkState / LeapQuant recurrent state hybrid', and 2026-12-12 'progressive KV cache quantization long reasoning hybrid linear attention Qwen3.5 PM-KVQ comparison 2026'. Live through 2026-12-13 'after:2026-12-12 GDN recurrent state elastic precision demotion KV cache active decode Qwen3.5', 'recurrent state mixed precision online KV budget hybrid changing precision mid decoding adaptive Qwen3.5 December 2026'. Opened StateTier, LoReS, ReplaySSM, GGA+PW, PM-KVQ and the PM-KVQ release. Grepped HISTORY, experiment index, claims, outcomes and graveyard for progressive KV, active-state switching, state precision and joint allocation."
  nearest: "arXiv:2612.07603 §3 and Appendix running-versus-resting rounding experiment; arXiv:2505.18610 §3.1 Fig.1 and github:thu-nics/PM-KVQ README; arXiv:2611.01864 Appendix G Table 20; arXiv:2610.13778 §7.4 Table 2. E-0108 running, E-0100 audited hold, E-0078 exploratory done, C-0159 parked, C-0164 hypothesized, E-0097/C-0163 audited kill."
  shown: "StateTier protects the active state and compresses resting copies. PM-KVQ progressively shrinks existing KV from 16 through 8, 4 and 2 bits with block allocation. E-0078 measured .433 versus .325 for progressive versus static KV2 on 120 hard MATH items at 97.8 MiB KV peak with PACE48. LoReS Qwen3.5 AIME INT8 SR scored 79.5 versus RTN 54.0 and FP32 82.3. ReplaySSM shared FP8+SR remained within FP32 benchmark noise. E-0108 owns the static grid only."
  open: "Whether delaying a whole-state demotion beats the strongest feasible continuous-state and progressive-KV recipes on W4 4B at identical physical byte caps."
  reason: "The proposed WIN can select .76 over A=.71 and B=.72 while progressive KV over continuously FP32 state or a feasible static SR state scores .78. Static KV2+FP32 cannot stand in for progressive KV+FP32. The proposed B also omits published PM-KVQ operations. The 8.55 KiB K3 estimate differs from the stated g128 codec's 6.5 KiB, materially changing exposure. No precision rejection is inferred from unavailable item-level data. A loss against B cannot retire partial-state schedules."
  contribution: "An equal-peak victory over the strongest continuous-state and progressive-KV alternatives would justify a per-request whole-state precision transition during long hybrid decoding."
  repair: "Contest the switch against faithful feasible progressive KV with uninterrupted FP32, strong static stochastic-rounding state codecs with progressive KV, and the best static cell. Reconcile the physical codec bytes, include conversion workspace, and derive exposure from the corrected limits. Restrict retirement to the tested whole-state policy."
  accept_if: "Re-gate after the comparator set and common peak accounting are fixed and the reachable paired gain against the strongest eligible recipe is priced."
- id: "K2"
  verdict: PARK
  class: strong
  pattern: ""
  parent: ""
  missing: "The reachable failure fraction of the matched whole-state switch. On eligible items run the common projected-FP32 prefix and single-switch comparator, logging the first partial-demotion opportunity and final correctness. At n=600 fewer than 36 reachable comparator failures makes the +6 pp WIN impossible even with perfect recovery, so retire this tier. At least 36 with sufficient paired headroom warrants proceeding to the matched-cost partial-state comparison, subject to the proposed implementation checks."
  searched: "2026-12-13. Reused 2026-12-13 'Gated DeltaNet mixed precision value orthogonal rotation projected dimensions state quantization split high precision value columns per token Qwen3.5 arxiv', 'Qwen3.5 dynamic precision mid-generation switching recurrent state early high precision resource pressure 2026 arxiv KV budget progressively compress split precision hybrid state downgrade', and 'Qwen3.5 GDN FP8 stochastic rounding state long reasoning LeapQuant 4B checkpoint quantization Qwen3.5-4B 2026 arxiv'. Live through 2026-12-13 'after:2026-12-12 DeltaNet nested value subspace bitplane column FP8 state compression KV pressure', 'Gated DeltaNet value progressive precision demotion state quantization elastic rank decode KV budget December 2026'. Opened Plane, ReplaySSM, GGA+PW, LoReS and StateTier. Grepped HISTORY, experiment index, claims, outcomes and graveyard for value directions, state subspaces, progressive precision, recurrent allocation and FP8 SR."
  nearest: "arXiv:2612.02307 §3 equations 1–3 and Proposition 1, §4; arXiv:2610.13778 §7.4 and Appendix E.4.6; arXiv:2610.39931 Tables 7–8; arXiv:2612.07603 §3. E-0108 running, E-0074 exploratory done/C-0157 parked, E-0050 audited kill/C-0146 refuted/G-0165, E-0082 exploratory done/C-0154 parked, E-0078 exploratory done."
  shown: "Plane establishes fixed value-projection invariance and readout-moment calibration, with 7.21x persistent-state compression on 4B at 4K prompts. GGA+PW gives 69.83% versus STEP+PW 63.67% at 5.784 versus 5.790 bits/value on seven reasoning tasks. ReplaySSM shared FP8 checkpoints remain within FP32 benchmark noise. G-0165 killed an update-direction counting rule against GGA, with revival requiring matched gradient weighting and a 2 pp victory or a verified direction-versus-magnitude contrast. K2 uses a different transition-derived operation. No internal result tests progressive value-column demotion."
  open: "Can nested value-direction demotion recover at least 6 pp over every eligible static, progressive-KV and whole-state policy at 126 MiB and matched latency on fresh W4 4B MATH?"
  reason: "Against a common-prefix single switch the maximum positive paired gain is the fraction reaching divergence and failing under the control. The first transition is around 11.6–11.8K total tokens. The cited 8–16K bin cannot establish that ceiling. The required control trajectories and fresh-item manifest are missing in packet. At n=600 and q=.30 the projected paired 95% half-width is 4.4 pp. The projected eight-arm generation cost is 6.24 GPU-h at 3500 tok/s, excluding calibration, prefill, compilation and new-kernel overhead. No cap failure is established."
  contribution: "A victory would establish that a hybrid server can exchange individual recurrent value directions for growing KV capacity and outperform whole-state demotion and KV-only scheduling at equal peak memory and latency. A valid loss retires this nested readout-basis policy at the specified tier."
  repair: "Measure the reachable failure ceiling with equivalent common-prefix arithmetic, retaining the conventional dense single switch as a serving rival. Use the actual eligible count and paired discordance to price the contest. Preserve the distinction between a method victory and a causal claim about eigenvector ordering."
  accept_if: "Re-gate when the reachable-failure measurement leaves adequate headroom for the six-point paired contest and the proposed preliminary resource checks establish an eligible implementation."
```

```searches
searches:
- date: "2026-12-13"
  query: "after:2026-12-12 GDN recurrent state elastic precision demotion KV cache active decode Qwen3.5"
  where: "web and arXiv"
  found: []
  conclusion: "No newer verified active-state demotion contest under a common KV and state cap."
- date: "2026-12-13"
  query: "after:2026-12-12 DeltaNet nested value subspace bitplane column FP8 state compression KV pressure"
  where: "web and arXiv"
  found: []
  conclusion: "No newer verified progressive precision exchange across value columns."
- date: "2026-12-13"
  query: "Gated DeltaNet value progressive precision demotion state quantization elastic rank decode KV budget December 2026"
  where: "arXiv and paper methods"
  found: ["arXiv:2612.02307", "arXiv:2608.27513"]
  conclusion: "Fixed projected subspaces and decay-aware precision are established. Growing-KV-driven value-direction demotion remains open."
- date: "2026-12-13"
  query: "recurrent state mixed precision online KV budget hybrid changing precision mid decoding adaptive Qwen3.5 December 2026"
  where: "web, arXiv primary papers and PM-KVQ release"
  found: ["arXiv:2612.07603", "arXiv:2611.01864", "arXiv:2610.13778", "arXiv:2505.18610"]
  conclusion: "Continuous FP32 with progressive KV and static stochastic-rounding state policies remain live rivals. The LoReS full text supplies an AIME comparison absent from the abstract-only map entry."
refs:
- id: "arXiv:2611.01864"
  url: "https://arxiv.org/pdf/2611.01864"
  passage: "Appendix G Table 20, Qwen3.5 AIME avg@32, value-axis INT8 SR 79.5 versus RTN 54.0 and FP32 82.3."
papers: []
```