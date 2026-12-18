**Verdict: valid, with one scope gap.** Every step checks out, and I found no counterexample under A1–A2. The proof is general over cache-event schedules. But its PW-specific content (steps 1–2 and the timing prediction) models per-token decode, and that is a stride-1 schedule, which the task and D-144 rule out. The derivation never says what the permitted strided protocol actually does at its events. The forecast is still not ready: there is no number for any real plan.

## 1. Steps

| Step | Check |
|---|---|
| 1–2 | **Correct.** Expanding `L_t = Q_b(Z_t) + retained branches + new pair` gives `A_t L_{t−1} + B_t + D_t + N_t + e_t^b`. The evicted branch is counted once. Both η and ρ follow. Unrolling (1) and the bound `‖Φ‖ ≤ ∏γ` both hold. |
| 3 | **Correct.** The finite-path J̄ is exact for positive ε. The expansion in (2) is an identity. |
| 4 | **Correct.** This closes review 1's gap. Eq. (4) is the total adjoint, because layer ℓ's inputs cannot depend on layer ℓ's own outputs, so `g^full` does not double-count. The fixture gives `0 / (1/T) / (1/(2N_h))`. Eq. (7) and its reversal condition are correct. |
| 5 | **Correct.** The codec level spacings are 2rc at 2 bits and rc at 3 and 4 bits. The non-identifiability of the carry term (f_t) returns, as the derivation states. |
| 6 | **Correct.** The per-format induction holds under A1–A2. The token-local backward is correct by causality. The arithmetic checks: 48 MiB per format, 6 GiB for the vector table, and a 7.33× reduction. |
| 7 | **Correct.** The root margin, (9), (10) and (11) all hold, and (11) cannot be tightened using norms alone. For `B_max`, `‖r/s‖ < √d_v` holds. |
| 8 | **Correct.** One small slip: (13) gives 67 plans at g = 0.15, not 66. It does not affect the decision. |

## 2–3. Counterexample and assumptions

- **Counterexample:** none. The statement is close to definitional: the projection is linear and the heads are separable.
- **A1:** plausible. Qwen3.5's key-head sharing enters only through the clamped inputs.
- **A2:** the projection reduction error can be bounded a priori, so ε_P is not circular in the clamped setting.
- **A3 and A4:** used only for the design and the diagnostics.
- **Scope gap (the protocol).** The agreed target is "from the actual GGA+PW write path", and deployed decode re-quantizes at every token.
  - **Per-token replay:** steps 1–2 model the m=8 rank-1 branches. A 16K teacher-forced replay of them is a stride-1 run, which the task forbids. The design's live arms (deciding test, item 4) would be stride-1 live runs.
  - **Strided replay:** at stride s, a chunk write has rank up to s. If the boundary follows the prefill path ("empty decode queue"), the terms D_t and N_t vanish. There are then about s times fewer re-quantization events.
  - **Effect:** C_w measured under the permitted protocol is a different accumulated-write process from deployment. This is the cadence term in cak1 step 7, and the derivation does not address it.
  - A local clamped sweep over captured q, k, v and gates is not a network forward. It might be argued not to count as a "stride-1 run", but the derivation has to say so, and the live arm still cannot be run that way.

## 4. Consequences

- Keeping Eq. 8, and using the table only as a candidate reranker of the clamped order, follows from the statement.
- The derivation correctly says that neither answer (a) nor (b) is established. It also gives no sign at 7 MB or for D82 vs DG82.
- On task item 4, the table is an amortized measurement, not a model forecast. The derivation should say plainly: "C_w is a measurement used to rerank plans."

## 5. Value

- **Already known:** the recurrence (STEPQuant), the signed products and the margin rule (cak1 steps 4, 5 and 8), and the one-sweep-per-width count (proposed in review 1).
- **New:** the step 4 separation of Eq. 8 from C_w into future-token sensitivity, cross-read contraction, coordinate products and source differences, with matched ablations.
- **Feasibility answers:** correct, including the 0.26 / 0.346 resolution figures and the D82/DG82 bytes and score difference.

## 6–8. Design and readiness

- The design follows from the statement and differs from Eq. 8. It makes the same decisions as direct per-plan clamped replay, so it adds speed, not a new rule.
- Its deciding test needs a cache-event schedule that is both permitted and the deployed one. As written, it cannot have both.
- No real-plan value is given for D̂, D_0, ε_P or C_w variance. The only signed real-plan forecast is a judgment. The numerical predictions are identities, fixtures or a units check.

```proof_review
verdict: "valid"
points: [{at: "consequence / design (steps 1-2, deciding test 3-4)", issue: "Steps 1-2 and the i+8/i+9 timing prediction model per-token decode PW (rank-1 FP8 branches). Replaying that over a 16K stream is a stride-1 run, which the task and D-144 forbid; the live teacher-forced arms certainly are. At a permitted stride s, a chunk write has rank up to s; if the boundary follows the prefill path ('empty decode queue'), D_t and N_t vanish and there are about s times fewer re-quantizations. So clamped/live C_w under the permitted protocol measures a different accumulated-write process from the deployed GGA+PW path the task names, and the derivation never reconciles them (the cak1 step 7 cadence term)", fix: "State the event schedule of the permitted harness (what Q_b and the queue do at a stride-s boundary in fq125), re-derive eta for it, and either (i) argue that head-local clamped sweeps over captured inputs are not stride-1 runs and use per-token cadence only for them, or (ii) add the cadence difference C(per-token) - C(stride s) as an explicit term with a check on one stream"}, {at: "statement / task item 4", issue: "The 'cheaper forecast' is an exact amortized replay; its decisions equal direct per-plan clamped replay, and the 7.33x refers to local head recurrences only, not the reference forward, two backwards and capture, which dominate", fix: "Say plainly that C_w is a measurement used to rerank plans (the task's fallback answer) until the break-even condition in step 6 is measured"}]
counterexample: "none. Under A1-A2 the table identity, the R-sweep count and the root-margin certificate all hold"
scope: "Clamped C_w (and the C_full diagnostic) at fixed reference inputs, W4, K3, tokens and a fixed cache-event schedule, with headwise gated normalization and validated arithmetic allowances. The PW-specific source terms and timing hold for per-token decode only. Under the permitted strided protocol the events differ and C_w measures a different write process from deployment. No live-order, accuracy, 7 MB sign or D82-vs-DG82 sign claim follows"
open: [{assumption: "Live transfer of the clamped order (former A3)", decision_it_changes: "Whether the table may rerank plans at all, or only live replay may", cheapest_check: "Measurement: clamped vs live signed traces for the pilot pair and one reserved plan on one generic stream, with exact repeats and a qualified same-plan perturbation"}, {assumption: "Cadence: C_w at the permitted stride ranks plans as per-token-cadence C_w does", decision_it_changes: "Whether a permitted-protocol C_w is the agreed target on the deployed write path", cheapest_check: "Argument from the fq125 strided code path, then head-local clamped sweeps at stride s vs per-token cadence on one captured stream (no network stride-1 forward), comparing the plan order"}, {assumption: "Token-local gradient adequacy (future-token paths do not reorder)", decision_it_changes: "Whether a disagreement with Eq. 8 counts against Eq. 8 or against C_w", cheapest_check: "One uncut backward (about 90 s, 29.3 GiB at 16.5K per E-0138), rescoring the same delta with g_full"}, {assumption: "Within-layer head and time products large enough to change the order", decision_it_changes: "Answer (a) vs (b): pursue C_w or keep Eq. 8", cheapest_check: "From the table: Delta B vs Delta W + Delta H in Eq. (7) on the locked K3 pairs"}, {assumption: "Carry-dependent writes matter beyond the clean rival", decision_it_changes: "Whether the added write mechanism is kept", cheapest_check: "Measurement: u_P and v_P for the pilot pair, Eq. (10) on one stream, with 2-bit growth heads reported separately"}, {assumption: "A1-A2 kernel correspondence", decision_it_changes: "Whether one table entry per head and format is valid", cheapest_check: "Unit test: two mixed-width layers reassembled from sweeps at prefill, first read, first eviction and a 128-token boundary"}]
design: "unsupported: the table follows from the statement and differs from Eq. 8 (it makes the same decisions as direct per-plan clamped replay, so it adds speed, not a new rule), but the deciding test needs a cache-event schedule that is both permitted and the deployed one; per-token PW replay is stride 1, and at stride s the PW terms modeled in steps 1-2 do not apply"
predictive: "not ready: no derived value for D_hat, D_0, epsilon_P, u_P, v_P, B_max or C_w variance for any real plan; no 16K Eq. 8 table; no held-out fact predicted; the only signed real-plan forecast (DG82 below D82) is a judgment, and the rival's numbers for the same pair are unmeasured. The numerical predictions are identities, fixtures or a units check"
```
