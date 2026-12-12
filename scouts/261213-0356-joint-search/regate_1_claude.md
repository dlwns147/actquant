# Re-gate of revise_1 (K1, K2)

`process/frontier.md` is still missing from the packet. The PI notes say the E-0108 per-bin tables exist, but they are outside this folder, so I did not read them. The revision adds no new paper, method or setting, so I reused this conversation's searches (searches.jsonl:1025, :1027 and :891, plus my two web checks on 2026-12-13). I ran no new search.

## K1: late state switch vs static and KV-schedule recipes at one reserved peak

**1. Is my earlier reason removed? Yes.**
- **Earlier reason:** "Outcomes (a) and (b) both select 'fp32 until the reservation binds, then compress' … Concrete rival … fp32 state + KV progressive … or static KV2+fp32 … which the design never runs."
- **Answering clauses:** arms 1–3 are now "static K3S5 / static KV2+fp32 / fp32 state + progressive KV (4->3->2 bits sized to the cap)". The estimand is "late switch minus the best of {…}". The rule "Hazard and the time-shape of damage are not in WIN" makes the cause secondary, so it can no longer decide the recipe.

**Codex's objections:**
- Constant hazard satisfied WIN (A=.917): removed, because WIN no longer contains A.
- 6,000-token switch vs the binding point: removed, because L is now set from measured reserved bytes.
- Packed conversion and queue cost: priced into the cap.
- E-0108 rows: the PI notes say they exist.

**2. What the revision adds.** Two things: the fp32 → GGA+PW switch at the token where the reservation binds, and arm 5 (progressive KV combined with the switch). Nothing filed or found on the web schedules state precision over generation time. The nearest work keeps the state in tiers (StateTier, ReplaySSM) or applies the same principle to KV only (PM-KVQ, and E-0078 internally). Arm 4 is therefore a new recipe, not a pick among existing configurations.

**3. New objections.**

- **(N1, created by this revision; decides the verdict) The loss branch mostly cannot fire, and the inconclusive branch leaves D1 with nothing to ship.**
  - Changed clause: "KILL: any of arms 2, 3 or 1 is within 0.02 of arm 4 or better, with an interval excluding +0.04" together with "Inconclusive … Do not rerun arms."
  - At the author's own paired SE of 0.03, an upper bound below +0.04 needs an observed difference of about −0.019 or lower. If the true difference is 0, that happens about 26% of the time, so about 74% of ties end as "inconclusive".
  - The records point to a tie against arm 3:
    - Arm 4 is static KV3+fp32 until L, then more compression, so its expected ceiling is KV3+fp32.
    - E-0108 puts KV3+fp32 about 0.013 below KV4+fp32 (CI [−0.022, +0.048]).
    - At a 16K cap, arm 3 must drop to KV2 at about 8.3K, since KV4(L)+50 MB ≤ 135 MB. E-0078's progressive KV4→KV2 at 8K came out 0.025 below static KV4.
    - So the expected arm 4 minus arm 3 is about +0.012. Those results come from other units, so this does not prove anything. It does make the tie, and so the inconclusive branch, the likely outcome.
  - This reverses the contribution's claim that "a loss retires state schedules for D1".
- **(N2, created by this revision)** "Third recipe: arm 5 beats both arm 4 and arm 3 by ≥ +0.03" has no interval. A point estimate at SE 0.03 would ship the joint schedule on noise.
- **(N3, present earlier, first raised now)** The throughput tie-break ("ships on cost … measured packed throughput") cannot be measured now. CHARTER D3 says the packed engine still lacks state arms, and exec_21 is still working on the codec kernel. Not blocking: the correction below drops it.
- **Scope note, not blocking.** The win holds only under per-sequence reservation, which is the engine98 per-slot regime the E-0100 audit used. Under paged or aggregate accounting, the fp32 slot costs about 41 MB more for the first ~11K tokens. The scope line has to say this.

**4. Blocking objection if the others were fixed:** N1. A correction without new arms meets it, so it goes in `accept_if`.

**Contribution:** "Under per-sequence reservation, keeping the recurrent state in fp32 until the reservation binds and compressing it only then beats static and KV-schedule recipes at equal peak. Bytes can move from state to KV over generation time." **Class: moderate.** It is a new recipe that adds a time axis to the state. It is not strong: it applies PM-KVQ's principle (spend early reservation slack, compress later) to the state, it holds only under one accounting regime, and the records predict about a tie with arm 3.

## K2: does κ=2 change which recipe wins at one reserved peak?

**1. Is my earlier reason removed? Yes.**
- **Earlier reason:** "Step 2's method WIN … leaves out the equal-byte rival … Also derive what Prop. 1 predicts under the codec's per-head relative scales."
- **Answering clauses:** "Equal-byte rivals under κ2: KV2+fp32+κ2 and fp32+progressive KV+κ2 … If they land within 0.02 … the WIN does not fire" and "Relative-scale derivation … the bound predicts no change in relative error."
- **Codex's NLL-ratio artefact** is removed by "KL to the same-κ fp32 reference on matched recurrence inputs" and by making the cause secondary.

**2. What the revision adds.** κ is crossed with every K1 arm, and a KV4+GGA+PW+κ2 arm is added. Both are existing configurations, so there is nothing new to search.

**3. New objections.**

- **(M1, created by this revision; decides the class) Only a choice among existing configurations survives.**
  - Changed clauses: "The cause (KL ratio) never enters WIN. It only labels why a win or loss occurred" and "with per-head relative scales … the bound predicts no change in relative error."
  - The decisive contrast is now a grid of published components: κ=2 (2611.40077), GGA+PW, KIVI and PM-KVQ, at one byte level.
  - The original candidate's value came from the mechanism: decay as a substitute for state precision, predicted by the half-life bound. The revision demotes that mechanism to a label. Its own derivation predicts no relative-error change, and the hypothesis ("narrows the gap by at least half") is not in WIN.
  - A win would also not identify a substitution. KV losses are cap hits too (E-0090, E-0096), so generic shortening can lift whichever arm has more near-cap traces. That satisfies the WIN without any state-specific effect.
  - This reverses the class from strong to incremental.
- **(M2, created by this revision)** The added arm has no equal-byte rival. 151.7 vs 159.4 MB (KV4+GGA+PW+κ2 vs KV3+fp32) is a 5% gap, but the arms must match "within 2%". WIN also has two shots at success ("K3S5+κ2 (or KV4+GGA+PW+κ2)") with no multiplicity rule.
- **(M3, created by this revision)** KILL is a point estimate ("within 0.02 of it or better"), which conflicts with the interval-based inconclusive rule.

**4. Blocking objection if the others were fixed:** M1. Under the re-gate rule, a surviving question that is only a choice among existing configurations is rated incremental with `accept_if` empty.

```gate
gate:
- {id: "K1", verdict: REJECT, class: moderate, pattern: "", parent: "", missing: "", searched: "2026-12-13; reused searches.jsonl:1025 'time-varying precision schedule recurrent state KV cache hybrid linear attention decode length adaptive bits' (no length-dependent state precision schedule) and web 2026-12-13 'recurrent state precision switch during decoding late quantization linear attention hybrid long reasoning' (none); the revision adds no new component", nearest: "PM-KVQ 2505.18610 (progressive KV over generation); arXiv:2612.07603 StateTier (BF16 running -11.1 vs INT8 resting -0.6); arXiv:2610.13778 ReplaySSM; internal E-0078 progressive KV4->KV2 at 8K .433 vs static KV4 .458 vs static KV2 .325; E-0108 KV4 vs KV3 (fp32 state) +0.013 [-0.022,+0.048]", shown: "Progressive KV at equal peak comes within ~0.025 of static KV4 (E-0078); running-state rounding, not resting rounding, is the damage (StateTier); no state-precision schedule over generation time has been tested", open: "whether the reservation-bound fp32 -> GGA+PW switch beats fp32 + progressive KV, KV2+fp32 and K3S5 at one reserved per-sequence peak on MATH 8-16K", reason: "Earlier reason removed (arms 1-3 added; cause out of WIN; L from measured bytes). N1 (created by this revision): 'KILL … with an interval excluding +0.04' plus 'Inconclusive … Do not rerun arms' needs observed <= -0.019 at the stated SE 0.03, about 26% under a true tie. The records predict a tie with arm 3 (arm-4 ceiling is KV3+fp32 = KV4 - 0.013; arm 3 is about KV4 - 0.025 from E-0078; expected difference about +0.012), so the likely outcome leaves D1 without a recipe and the claimed 'loss retires state schedules' does not occur. N2: the arm-5 rule has no interval. N3: the throughput tie-break cannot be measured (D3 has no packed state arm). Scope: per-sequence reservation only; under paged / aggregate accounting the fp32 slot costs about 41 MB more for the first ~11K tokens.", contribution: "Under per-sequence reservation, keeping the recurrent state in fp32 until the reservation binds and compressing it only then beats static and KV-schedule recipes at equal peak, adding a time axis to state allocation (and if it loses, KV-only schedules are the D1 recipe).", repair: "Apply accept_if; no new arm, unit or run.", accept_if: "Replace the KILL / third-recipe / cheaper-recipe / inconclusive rules with: arm 4 ships only on WIN (>= +0.04 over the best of arms 1-3 on MATH 8-16K, 95% lower bound > 0, <8K and RULER-hard each no worse than -0.02 vs the best static arm). Arm 5 ships instead only if its 95% lower bound vs both arm 3 and arm 4 is > 0. Otherwise D1 ships the arm among 1-3 with the highest 8-16K point estimate. State schedules are retired for D1 under per-sequence reservation (Qwen3.5-4B, W4, 16K cap, KV 2-4 b, GGA+PW 5.78 b) when the 95% upper bound of arm 4 minus the best of arms 1-3 is < +0.04; otherwise they are recorded as unresolved with that upper bound. The throughput tie-break is dropped until engine98 has a packed state arm. Scope line: per-sequence reservation only; not claimed under paged / aggregate memory accounting."}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "peripheral", parent: "", missing: "", searched: "2026-12-13; reused searches.jsonl:1027 'Forget Faster Think Shorter arXiv 2611.40077 (abstract)' (no interaction with state quantization), :891 (2026-12-10, no follow-up) and web 2026-12-13 'decay scaling forget gate multiplier quantized recurrent state error hybrid Gated DeltaNet 2026' (none); the revision adds only existing configurations", nearest: "arXiv:2611.40077 (κ=2 shortens Qwen3.5 thinking 11.7-18.6%, no detected loss; open: interaction with quantization); arXiv:2608.27513 DAMP; arXiv:2611.38968 Prop. 1 / §7.2; internal E-0090 / E-0096 (KV loss = cap hits), E-0082, E-0075", shown: "κ=2 is roughly free on fp; the half-life bound does not rank layers; KV and state losses on long outputs are both cap hits", open: "whether κ=2 moves the matched-peak optimum toward a compressed state; as revised, only as a selection among existing configurations", reason: "Earlier reason removed (equal-byte κ2 rivals added; relative-scale derivation stated). M1 (created by this revision; decides the class): 'The cause (KL ratio) never enters WIN. It only labels why a win or loss occurred', together with the derivation that the bound 'predicts no change in relative error', leaves a grid over published components (κ=2, GGA+PW, KIVI, PM-KVQ) as the decisive contrast. Generic shortening can also satisfy the WIN through near-cap mass, so a win does not establish decay-for-precision substitution. Per the re-gate rule that is incremental, with accept_if empty. M2: KV4+GGA+PW+κ2 (151.7 MB) has no rival within the 2% byte match (KV3+fp32 is 159.4 MB), and WIN has two shots with no multiplicity rule. M3: KILL is a point estimate, which conflicts with the interval-based inconclusive rule.", contribution: "As revised: 'which existing KV/state cell wins at 135 MB once κ=2 is applied to every arm', which is a configuration choice.", repair: "To rate moderate or strong, the decisive comparison must again test a mechanism-derived recipe, not a configuration grid. Either (i) a recipe that follows from the consequence-horizon account (e.g. κ applied per head / layer from the measured state-error consequence, or only where the state is compressed) against uniform κ2 and the equal-byte κ2 KV arms; or (ii) a decisive κ x codec interaction at equal bytes that generic shortening cannot produce (condition on, or match, each arm's near-cap mass). Fix M2 (match KV4+GGA+PW+κ2 to a rival within 2%, or drop it) and M3 (interval-based KILL). If none of this is wanted, fold κ into K1 as a length control applied to every arm.", accept_if: ""}
```

```searches
searches: []
refs: []
papers: []
```
