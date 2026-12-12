**Reject both candidates as submitted.** L1 asks a strong deployment question, but its proposed peak budget rules out its long-generation arm. L2 leaves a real low-bit allocation question open, but its WIN can select the wrong memory to compress. Neither prior experiment tested the full proposed intervention, so neither rejection is a MERGE.

### L1 — The handoff does not buy capacity at the stated peak

Using L1’s own byte model, FP32 state plus KV4 at 8K leaves 64 MiB for KV. After promotion, FP32 state plus **KV2 at 32K needs 128 MiB for KV alone**. Even converting every row to two bits exhausts the stated budget at 16K, before scales, prompt tokens, or conversion workspace. The proposed 10K crossover establishes when one demotion can pay for one promotion. It does not establish that the request can finish under the ceiling.

Raising the ceiling to admit 32K exposes the decisive rival. With 128 MiB available for KV alongside FP32 state, the engine can keep **FP32 state and the identical KV4 prefix through 10K** for about 80 MiB of KV payload, then apply exactly L1’s demotion. Both recipes have the same final footprint. L1 spends early accuracy on state compression without identifying any extra KV fidelity those bytes purchase. This matters empirically. E-0078 already gained 10.8 points from progressive KV alone at matched cap peak on 120 hard MATH items with PACE48 held fixed. E-0100’s audited hold favored KV compression in every bin under reserved-slot accounting. Its descriptive KV3→KV2 comparison across items does not identify when to switch within an item. [PM-KVQ §§3.1–3.4](https://arxiv.org/html/2505.18610v1#S3) · [Joint KV and state quantization §4.1 and allocation table](https://arxiv.org/html/2611.38968v1)

Stage A cannot rescue the comparison. An item selected because S5 capped and FP32 finished can finish on another draw under S5. The relevant control branches from the **same S5 prefix and state** at 4K and continues S5. A fresh FP32 run does not estimate that recovery rate. Also, the joint paper’s one-time commitment argument concerns a stored **KV row**. It gives no time by which generated text becomes irrecoverable. Even genuine recovery would establish only that future higher-precision writes help on selected failures. Finally, with 90 short items, even zero observed harmful flips leaves a one-sided 95% upper bound of roughly 3.3% on their rate. The proposed short-arm result cannot certify a one-point loss margin from that observation alone. [Joint KV and state quantization, introduction and §4](https://arxiv.org/html/2611.38968v1)

### L2 — The proposed WIN can leave KV compression cheaper

The candidate supplies a counterexample to its decision rule. In its descriptive 16–32K bin, GGA+PW loses 31.7 points for 41.2 MB, about **0.77 points/MB**. Its reported excess over KV3→KV2 is 0.56, putting the KV cost near **0.21 points/MB**. An SR codec that leaves exactly one-third of the GGA+PW loss scores **0.26 points/MB**. Give bf16-SR complete recovery as well. Both WIN conditions now hold, yet KV remains cheaper in the very bin L2 says should reverse. These are approximate descriptive costs, but the logical defect needs no additional data.

The two widths also start from different evidence. On Qwen3.5-9B, same-width hash-based bf16 SR already restored accuracy from 70.8% to 85.6% and cap counts from 223 to 113, against 118 for FP32. At low bits, E-0067 found that Weyl dither inside PW **lost** 10 points at the 8K cap and 12 at 4K on its 4B GSM8K development set. That is adverse evidence for treating the codecs as interchangeable, while leaving randomized SR on 32K MATH open. E-0064’s audited hold likewise found that the error-feedback recipe priced at equal bytes underperformed RTN-8. A feedback buffer changes which recipe fits. [Lost in Rounding §6, Table 3](https://arxiv.org/html/2611.12127v1#S6) · [Preserving Updates, error compensation and low-rank bypass](https://arxiv.org/html/2610.15709v1)

A low-bit SR loss would retire that codec as a deployment choice only if another recipe actually beats it at the same peak. It would not select a structural bypass or establish lost updates as the cause. G-0165 already killed a direction-based allocator against GGA by 14 points. Its revival requires a byte- and gradient-matched allocation win of at least two points, or a realized-edit comparison separating direction from magnitude. L2 supplies neither. The worthwhile question is which allocation wins on capped reasoning once the strongest state and KV recipes are charged their actual bytes.

The supplied workspace lacks `process/frontier.md`. I used the named comparator papers, the corresponding frontier descriptions in `HISTORY.md`, and the audited outcomes. The live search through December 12 did not surface a paper settling either exact comparison.

```gate
gate:
  - id: L1
    verdict: REJECT
    class: strong
    pattern: ""
    parent: ""
    missing: ""
    searched: "Reused 2026-12-10 «progressive mixed-precision KV cache hybrid model recurrent state long decoding dynamic precision 2026 arXiv» and 2026-12-12 «progressive KV cache quantization long reasoning hybrid linear attention Qwen3.5 PM-KVQ comparison 2026». Live 2026-12-12 «hybrid recurrent state precision promotion mid generation progressive KV demotion byte budget after:2026-12-09»."
    nearest: "2505.18610 §§3.1–3.4, progressive shrinking of existing rows and block-wise final precision. 2611.38968 §4.1 and allocation table, static store-time quantization. E-0078/C-0159, exploratory feasibility done. E-0100, audited hold."
    shown: "PM-KVQ already exploits early headroom. E-0078 measured KV4→2 versus static KV2 at 97.8 MiB cap KV peak, 43.3% versus 32.5% with the state codec fixed. E-0100 compared whole-run allocations. Neither switched the running state's precision."
    open: "At a peak that admits the full 32K trajectory, can early state compression purchase otherwise infeasible KV fidelity and improve capped accuracy over the best fixed-state progressive-KV recipe?"
    reason: "The stated budget admits at most 16K two-bit rows after promotion. At a payload budget admitting 32K, FP32 state can already carry L1's KV4 prefix through the proposed 10K switch and use identical KV thereafter. Recovery on selected S5 failures cannot distinguish those deployment recipes."
    contribution: "A win would justify scheduling both memories under one serving ceiling. A loss to the matched fixed-state schedule would retire that handoff for the tested model, horizon and byte tier."
    repair: "Specify a full-horizon packed allocation where compressed state buys KV rows or precision unavailable with FP32 state, including reserved bytes and conversion peak. Compare against the same KV schedule wherever feasible and the best fixed-state PM-KVQ or static allocation. Scope any loss to that handoff."
  - id: L2
    verdict: REJECT
    class: moderate
    pattern: association-as-mechanism
    parent: ""
    missing: ""
    searched: "Reused 2026-12-12 «recurrent state quantization hybrid reasoning output length stochastic rounding Qwen3.5 long generation rounding AIME; ReplaySSM reasoning length capped hybrid replay state» and «linear attention recurrent state quantization long generation Gated DeltaNet hybrid 2026 arXiv». Live 2026-12-12 «Gated DeltaNet stochastic rounding low bit recurrent state long reasoning KV crossover after:2026-12-09»."
    nearest: "2611.12127 §6 Table 3, bf16 SR at equal width. 2610.15709, low-rank bypass and directional rounding on refitted grids. C-0151/E-0064, audited hold. C-0153, parked, with E-0067 feasibility done. E-0100, audited hold. C-0146/G-0165, killed."
    shown: "Same-width bf16 recovery is published. Internal 4B evidence shows that the dither result changes with width and buffering. The parked low-bit parent tested Weyl inside PW at 4K and 8K, without a matched-peak KV allocation contest on 32K MATH."
    open: "Does a 4–6-bit SR state recipe change the best feasible KV/state allocation on 32K reasoning once scales, PW writes, feedback storage and reserved KV bytes are charged?"
    reason: "At the proposed WIN boundary the long-bin state cost can be 0.26 points/MB against about 0.21 for KV. The deployment choice therefore survives a WIN. Residual low-bit loss also fails to discriminate stochastic write variance from the proposed directional-loss account."
    contribution: "A direct low-bit win would identify a state codec worth buying before further KV demotion at the tested tier. A resolved loss would retain the better KV allocation and retire that state recipe there."
    repair: "Make paired capped accuracy of complete equal-peak allocations decide the result. Include the strongest feasible progressive-KV and buffered-state recipes, use bf16 SR as a reference, and treat rounding diagnostics as secondary. A bypass recommendation requires a direct bypass comparison."
```