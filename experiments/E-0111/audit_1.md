# Audit E-0111

## Recomputed verdict

**KILL both tested switch policies. Retain PK for the MATH reservation regime.** The numerical retirement decision survives the checks I could perform. The combined policy's RULER guardrail is invalid because its conversion exceeds the registered reservation.

The binding `accept_if` supersedes the earlier candidate rules. Neither switch reaches the required +0.04 accuracy improvement, and both reported upper bounds exclude it.

| Binding MATH 8–16K row | Accuracy | Difference vs best incumbent | 95% interval | Decision |
|---|---:|---:|---:|---|
| K3S5 | 0.52698 | −0.07614 | Unavailable | Incumbent |
| K2 + fp32 | 0.43046 | −0.17266 | Unavailable | Incumbent |
| PK + fp32 | 0.60312 | 0 | Reference | Retain |
| LS | 0.60731 | +0.00420 | [−0.01978, +0.02818] | Retire |
| LSP_pm | 0.55336 | −0.04976 | [−0.07134, −0.02818] | Retire |

LS's advantage is inside sampling noise. Its upper bound falls 0.01182 below the retirement threshold. LSP_pm's upper bound falls 0.06818 below it. The conditional arm-5-versus-arm-4 shipping test is inapplicable.

The reported means correspond to 879, 718, 1,006, 1,013 and 923 correct generations respectively out of 1,668. The adjustment uses an identical coefficient across arms, so it cancels in every paired contrast. The adjusted and unadjusted intervals agree, as expected. PK was selected in all 10,000 reported primary bootstrap draws.

**Verification limitation.** I checked the arithmetic against the retained aggregates, sampled primary rows and independently counted matching intermediate generation records. I did not independently reconstruct all 2,780 primary item scores or rerun the bootstrap under the read-once and no-code instructions. All confidence intervals below were inspected, not independently recomputed. `verdict_record.json` is absent. The retained final analysis records the same qualification, retirement and incumbent decisions.

## Per level and outputs

### MATH and ZebraLogic

All arms use the Qwen3.5-4B W4 hybrid configuration. The MATH cap is 16,384 generated tokens.

| Arm | MATH 8–16K cap rate | Uncapped wrong | Mean tokens | MATH 4–8K accuracy | Zebra cell / exact |
|---|---:|---:|---:|---:|---:|
| K3S5 | 45.26% | 2.04% | 12,224 | 84.53% | 72.32% / 68.42% |
| K2 | 55.52% | 1.44% | 13,451 | 77.55% | 52.03% / 49.34% |
| PK | 36.93% | 2.76% | 11,596 | 87.61% | 79.63% / 76.32% |
| LS | 36.45% | 2.82% | 11,674 | 87.80% | 79.45% / 76.75% |
| LSP_pm | 42.33% | 2.34% | 11,904 | 85.41% | 76.85% / 74.34% |

The primary LS–PK difference amounts to seven additional correct generations. Eight fewer capped generations and one additional uncapped error account for it. The combined policy loses primarily through increased capping.

Independent counts from the intermediate production records, matched to the A0 8–16K screen, give the following correct counts.

| Arm | Seed 0 | Seed 1 |
|---|---:|---:|
| K3S5 | 284/556 | 300/556 |
| K2 | 245/556 | 224/556 |
| LS | 334/556 | 333/556 |
| LSP_pm | 311/556 | 299/556 |
| PK | 176/310 | 180/309 |

The intermediate PK snapshot is incomplete and cannot establish seed-specific final contrasts.

| Secondary comparison | LS | LSP_pm |
|---|---:|---:|
| MATH 4–8K vs best static | +0.03270 | +0.00881 |
| MATH 4–16K vs best incumbent | +0.00307 [−0.01197, +0.01842] | −0.03622 [−0.05095, −0.02210] |
| Zebra 4–16K cell accuracy vs best incumbent | −0.00184 [−0.03934, +0.03698] | −0.02785 [−0.06234, +0.00551] |

Both observed short-MATH point estimates pass −0.02. The retained short guardrail covers 530 items with A0 length 4–8K. It excludes the 284 screened items below 4K. The separate Zebra length strata contain 36 and 116 eligible items, but I could not verify their individual contrasts.

**Output inspection.** On `math|1007`, LS seed 1 switches and finishes after 14,134 tokens with the correct boxed 5. PK and LSP_pm both reach 16,384 tokens on seeds 0 and 1 while continuing algebraic checks. All five arms cap on seed 2 for that item. On `math|1004`, LS produces both boxed `60000` and `60,000`, with the latter finishing before the switch. The sampled Zebra output contains a structured house-by-house answer. No retained logits, token probabilities or margins were available to establish a confidence mechanism.

### RULER-hard

The following are differences against the best static arm at each length, computed from the retained task summary.

| Input | Best static | LS | LSP uniform | LS guard | LSP guard |
|---|---:|---:|---:|---|---|
| 8K | 0.9285 | +0.0005 | +0.0010 | Pass | Invalid reservation |
| 16K | 0.9045 | −0.0010 | −0.0010 | Pass | Invalid reservation |
| 32K | 0.9090 | +0.0005 | −0.0045 | Pass | Configuration unverified |

No paired guardrail confidence intervals were available. The registered guardrails use point estimates.

| Task | K3S5 8/16/32K | K2 | PK | LS | LSP uniform |
|---|---|---|---|---|---|
| CWE | .998/.998/.996 | .992/.972/.966 | .998/.972/.966 | 1/.994/.998 | .998/.994/.958 |
| MK3 | 1/1/1 | 1/1/1 | 1/1/1 | 1/1/1 | 1/1/1 |
| QA2 | .72/.62/.64 | .72/.62/.64 | .72/.62/.64 | .72/.62/.64 | .72/.62/.66 |
| VT | .996/1/1 | 1/1/1 | 1/1/1 | .996/1/1 | 1/1/1 |

At 32K, combined-switch CWE loses 0.038 against K3S5. The overall guardrail average masks this task-specific loss. PK also loses 0.030 on 32K CWE.

## Validity

- **PASS — Primary coverage.** Final records report 556 complete items × three seeds × five arms, 8,340 cells, zero duplicate keys. The primary export contains 2,780 rows. Independent exhaustive key reconciliation remains unverified.
- **FAIL — Secondary coverage.** The short guardrail excludes A0 outputs below 4K. The registered reverse-switch and encode/decode sham results were not identified.
- **PASS — RULER counts.** All 60 arm/task/length files contain 50 matching instances each.
- **PASS — Production scorer routing.** `score111b.py` calls `finalize87.score`, `tasks99.zebra_score` and `common106.score`. Their imported implementations are absent, so scorer internals and exhaustive format handling remain unchecked.
- **PASS — Fit/evaluation separation by design.** Screening uses a separate A0 seed range. Preparation excludes historical IDs, problem texts and calibration items. The PM allocation reads prior calibration sensitivities. Independent reconstruction of the historical exclusions was unavailable.
- **PASS — MATH baseline and rival configuration.** One 144,834,880-byte reservation, prompt allowance 2,048, aligned KV blocks, recurrent state, codec storage, scratch and conversion charges. LS switches at 9,472 total tokens and LSP_pm at 7,296. PK uses the calibrated allocation whose optimum is uniformly two final bits.
- **FAIL — RULER matched reservation and rival.** The combined arm uses the earlier uniform schedule. Its prompt-end conversion violates the 8K and 16K reservations on actual retained examples.
- **FAIL — Job accounting.** The top-level ledger contains launch/submission records and an analysis entry, without matching exit events for every run. Logs contain successful production exits and failed unit attempts. Complete ledger-to-log reconciliation and exact GPU-hour consumption could not be established.
- **PASS — Lock.** Computed SHA-256 matches `a3a273f9c65bfde3375109a42603cf2c7639a50f4dbc99bc917724849b13f14f`.
- **PASS — Runtime evidence.** Production timing records identify NVIDIA RTX PRO 6000 Blackwell Server Edition hardware on the gs15 execution path. No separate binding `Runs on` field was found. Per-row `ran_on` is supplied by the exporter.
- **FAIL — Smoke provenance.** `results/smoke/manifest.md` is absent. The gs15 smoke records exercise five arms, and the allocation and synthetic analysis tests pass. The initial short MATH smoke does not reach the switch. Later PM checks record decode switches. Exact smoked-to-production source identity remains unchecked.
- **PASS — Decision implementation.** The retained analysis applies incumbent reselection, the retirement upper bound and the conditional arm-selection rule. `final111.py` hardcodes its verdict text, so the numerical decision records are the appropriate evidence.
- **PASS — Figures.** No result figures were supplied to reconcile.
- **PASS — External citation existence.** All four named arXiv papers resolve with matching titles. Internal historical experiment claims could not be independently checked from this packet.

## Against published work

`related.md` is empty and the prereg has no dedicated published-reference table or numerical reproduction tolerance.

| Published reference | Published result | Ours | Difference and status |
|---|---|---|---|
| [StateTier, Table 1](https://arxiv.org/html/2612.07603v2), Qwen3.5-9B MATH-500 zero-shot BF16 running state | −11.1 ± 1.2 pp, 1 SE | No matching arm | Not comparable. Different model, state format and item selection. |
| [StateTier, Table 1](https://arxiv.org/html/2612.07603v2), INT8 resting state | −0.6 ± 0.9 pp, 1 SE | No matching arm | Not comparable. No resting-checkpoint treatment. |
| [PM-KVQ](https://arxiv.org/abs/2505.18610) | No registered numerical target | PK 0.60312 | Not comparable. Hybrid 4B W4, screened MATH, calibrated block allocation and stored-value requantization. Published-method reproduction remains open. |

The paper titles [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968) and [LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](https://arxiv.org/abs/2609.38166) also check out. Their mechanism claims have no corresponding numerical reproduction endpoint here. The experiment cannot establish whether accumulated rounding or constant hazard causes the observed losses.

## Findings

### D — Combined-switch RULER conversion exceeds the reservation

`res111.py:64` prices conversion at the derived switch length. `vllm111.py:509–512` performs conversion at the end of whole-prompt prefill whenever the prompt already crosses that length.

For `ru_cwe|16k|s106106|7`, the prompt is 16,317 tokens. The uniform schedule retains four-bit KV through 16,384. The registered byte model therefore charges:

- KV at the aligned prompt length: 150,995,264 bytes.
- FP32 state, codes, conversion workspace and convolution state: 72,688,640 bytes.
- Total: **223,683,904 bytes**, exceeding 190,981,440 by **32,702,464 bytes**.

The 8K CWE item 39 similarly requires 152,380,736 bytes against 136,455,488.

The guardrail changes from pass to invalid. The MATH retirement decision remains KILL because neither switch meets its primary threshold. The smallest correction is to account for the actual prefill-end conversion length when deriving feasible schedules and invalidate affected guardrail claims until they are evaluated within reservation.

### V — Combined-policy guardrail uses the uniform stand-in

`pm111.py` emits calibrated schedules only for MATH. The RULER runner applies uniform thresholds to all eight attention blocks. `ruler_summary.json` nevertheless assigns the uniform LSP result to `LSP_pm`.

The MATH combined policy retains four bits in four blocks and two in the remaining four. The RULER records establish no corresponding calibrated allocation. The smallest correction is to label those guardrails as uniform-policy evidence and leave calibrated combined-policy long-input performance unresolved.

```audit
pass: true
verdict: kill
interval: "Inspected selection-aware 95% intervals: LS +0.00420 [-0.01978, +0.02818], LSP_pm -0.04976 [-0.07134, -0.02818]. Both upper bounds below +0.04. Bootstrap not independently rerun."
full_run_verified: true
scope: "Retire the two tested state switches against progressive KV with fp32 state for screened Qwen3.5-4B W4 MATH A0 outputs 8192-16383, three seeds, fake-quant accuracy and a modeled 144834880-byte per-sequence reservation. Retain PK for this contest. No validated combined-policy RULER guardrail, below-4K guarantee, packed deployment result or general state-schedule retirement."
published:
  - {ref: "StateTier Table 1, Qwen3.5-9B MATH-500 ZS BF16 running", published: "-11.1 ± 1.2 pp (1 SE)", ours: null, diff: "unavailable", status: "not comparable", note: "Different model and running-state treatment."}
  - {ref: "StateTier Table 1, Qwen3.5-9B MATH-500 ZS INT8 resting", published: "-0.6 ± 0.9 pp (1 SE)", ours: null, diff: "unavailable", status: "not comparable", note: "No resting-state arm."}
  - {ref: "PM-KVQ 2505.18610", published: null, ours: 0.60312, diff: "unavailable", status: "not comparable", note: "Adapted progressive comparator on screened hybrid-model MATH. No registered published numerical target."}
blocking: []
nonblocking:
  - {class: D, flip: "kill -> kill; combined RULER guard pass -> invalid", bound: "16K conversion 223683904 B exceeds 190981440 B by 32702464 B. 8K conversion exceeds reservation by 15925248 B.", finding: "Whole-prompt prefill delays conversion beyond the priced switch point.", fix: "Price conversion at actual prefill end and exclude infeasible schedules from the guardrail."}
  - {class: V, flip: "kill -> kill; calibrated combined-policy RULER pass -> unresolved", bound: "Uniform LSP 32K CWE 0.958 versus K3S5 0.996. Calibrated MATH uses four 4-bit and four 2-bit final blocks.", finding: "Uniform RULER outputs are attributed to LSP_pm without length-specific calibrated allocation.", fix: "Separate uniform-policy evidence from the calibrated policy and withdraw its RULER pass."}
```