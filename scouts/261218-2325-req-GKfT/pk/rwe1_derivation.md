```derivation
status: "derive"
framing: >-
  refined: Which cost and plan order follow from the cache events actually executed at the permitted cadence, and what evidence would carry that order to live per-token GGA+PW? The archive establishes disagreements between Eq. 8 and accuracy. Their cause and the sign of the generic-text C_w contrast remain open. The original answers are incomplete. Two scores can agree in rank without being proportional, and a reversal can arise from sensitivity, the codec, or cadence even when cross terms vanish. W4, fixed K3, generic text, and a shared FP32-state reference are assumed. Transfer of the plan order is to be shown. This is a state-allocation comparison within the fixed K3 setting.

feasibility:
  nearest: >-
    [STEPQuant, Proposition 1 and Appendix A.1–A.2](https://arxiv.org/html/2609.38169v2) already gives the fixed-input recurrence, its read-before-write timing, and cross-step terms in cumulative squared readout error. [GGA, §4.2 and Appendix B.3–B.4](https://arxiv.org/html/2610.39931v1) already gives the writeback adjoint, the diagonal snapshot cost, and the decode queue. [PACE, §3](https://arxiv.org/html/2610.29545v1) gives cadence-dependent decay bounds and an accumulation model under independent injection errors. Its assumptions leave signed GGA+PW plan contrasts open. earlier/cak1.md proof steps 1, 3 and 7 already account for storage-event timing, signed products, and cadence. This revision specializes the storage events to fq125 and gives the paired cadence correction for the agreed readout cost.
  adds: >-
    Review dispositions. The schedule objection is fixed in steps 1–3 at the codec level. The external harness dispatch remains open and has a single trace check. The cheaper-forecast objection is fixed in step 4. C_w is a measurement used to rerank plans, with exact reuse possible under clamping. The live-transfer objection stands. Step 4 gives a sufficient certificate and identifies its missing inputs. The planning-count correction from review.md is 67 plans at gain 0.15 under the old extrapolation. The current archive resolution comes from E-0153 p4.
  forecast_vs_rival: >-
    The relevant forecast is the signed live cost gap D = C_w(A)−C_w(B) on the same generic tokens. Compare the recursive clamped replay and the PW-aligned clean-snapshot rival in those units. Eq. 8 and the long-memory rule supply rank predictions. Revision 1, step 7 gives the conservative range [−2B_max, 2B_max] for the recursive-minus-clean clamped gap difference on a fixed trace, where B_max is its reference-trace readout ceiling. The range contains zero and both signs. No supplied observation gives B_max in C_w units, a positive separation, or a bound on live or cadence transfer. The observed archive accuracy spread supplies no such bound.
  inputs:
    - what: "Locked K3 plans, widths, pivots, packed state bytes and archived 2K Eq. 8 scores"
      source: "facts/E-0153-p1.md, facts/E-0153-p2.md §6, and the locked plan records referenced by facts/E-0153-p3.md and facts/E-0153-p4.md"
    - what: "Actual cache events, logical state carry, prefill/decode dispatch, and accepted plan formats"
      source: "facts/fq125.py gives the hook semantics. Check the real runner with the dispatch trace in step 1."
    - what: "Per-head reference inputs, gated projected outputs, local loss adjoints, and signed recursive and clean traces"
      source: "check: one matched generic 16K reference capture with a post-out_proj hook and a token-local backward, followed by the two codec evaluations on the recorded schedule. E-0153-p3 §4 reports an existing pre-normalization hook only."
    - what: "Matched-horizon Eq. 8 and signed live repeat precision"
      source: "check: calibrate Eq. 8 on generic reference data and run matched same-path repeats and a qualified same-plan rounding control."
    - what: "Live per-token cadence correction on the common teacher-forced stream"
      source: "not observable from the permitted strided runs in this packet. The decision here does not depend on permission for a head-local per-token sweep."
  held_out: >-
    The smallest live diagnostic is one untouched generic 16,384-token stream and one locked exact-byte K3 pair, with a third plan reserved for confirmation. The archive verdict is a separate comparison on the 21-plan, 210-pair common-cell panel in E-0153 p4. Its overlap and builder composition make it a retrospective gate. Fresh plans and verdict items are needed for adoption.
  precision_needed: >-
    For a frozen recursive-versus-clean gap separation d in C_w units, require the paired live interval half-width plus validated arithmetic allowance to be smaller than |d|/2 to resolve a measurement centered on either prediction. Call a sign only when the paired interval excludes zero and clears the qualified same-plan spread. Pair by document and execution block for inference across streams. One document can settle only its own contrast. E-0153 p4 records 0.638 for 2K Eq. 8, about +0.27 as the first simulated detectable gain on the common cells, and 0.318–0.351 room to its repeatability ceilings. The locked 0.91 is a decision threshold. No C_w repeat precision is measured.
  blocked_by: >-
    The conditional mathematics is complete. A deployed forecast is blocked by the unobserved cadence correction and the absence of a resolvable real-plan separation. The cheapest permitted observation is the dispatch trace followed, if it qualifies, by the same-cadence pilot in Design. A reversal rules out clamped transfer on that contrast. Agreement supports only the observed cadence. Reopen the deployment decision when a validated bound on the paired cadence correction clears the observed margin, or when an authorized matched observation can resolve the deployed contrast.

model: |
  Let P be a headwise format plan, including FP16 pivots. For one head, S_t=A_t S_{t−1}+B_t is the reference recurrence, A_t=exp(gate_t)(I−β_t k_t k_tᵀ), B_t=β_t k_t v_tᵀ, and Φ_{t,i}=A_t⋯A_{i+1}. The query includes the kernel's normalization and scale. L_t is the logical plan state after the event at token t, E_t=L_t−S_t, η_t=E_t−A_t E_{t−1}, and ρ_t is the same-read correction to the raw state read. These are defined per head. On the live path, keys, values, gates, and queries can change. The fixed-input propagation below is for clamped replay.

  Write s_P(ℓ,t)=g_{ℓ,t}ᵀδ_{ℓ,t}(P), using the reference gradient of the loss at token t and the change in the layer's gated, projected recurrent output. Define ⟨x,y⟩_T=T⁻¹Σ_{ℓ,t}x_{ℓ,t}y_{ℓ,t}. Then C_w(P)=‖s_P‖²_T. The unweighted control is T⁻¹Σ_{ℓ,t}‖δ_{ℓ,t}(P)‖². The 128-token reporting blocks partition the same score and do not themselves establish codec event times. Lower cost is preferred.

assumptions:
  - id: A1
    statement: "Clamped comparisons share reference inputs, initial logical states, read positions and verified events. Each head uses its own state and selected format. Gated normalization is headwise and the real-valued output projection is linear."
    basis: "The referenced codec indexes state and queue by slot and head. Shared key inputs are fixed in the clamped comparison."
    check: "Reassemble two mixed-width layers from format sweeps at the first read, first eviction where present, and a 128-token boundary. Disagreement beyond A2 invalidates the corresponding table reduction."
  - id: A2
    statement: "The event equations describe the selected non-debug kernel in real arithmetic. For kernel comparisons retain the actual casts and reductions, or use independently validated storage and read arithmetic allowances."
    basis: "fq125 uses FP8 and FP16 conversions and BF16 readout casts. The fused read corrects a BF16-rounded base output."
    check: "Trace reconstructed states, readouts and queue scales at representative events. An allowance that fails this check cannot certify the plan margin."
  - id: A3
    statement: "For the chunk formula, each logged prefill segment consumes the same carried logical state slot and its end invokes MODE 0 after its reads. There are no other codec writes inside that segment."
    basis: "The post-core prefill hook implements this for requests and slots actually dispatched there."
    check: "One real-cache smoke stream with the event trace in step 1. A different dispatch changes the event list. A reset or overlapping replay requires episode-specific initial states and read masks."

statement: |
  Under A1–A3, a prefill boundary injects the residual of a full-state reconstruction or an FP16 pivot cast, with zero same-read codec correction. Normal decode instead has the queue and history sources in revision 1, steps 1–2. The two cadences are related by the signed cost correction in step 3. An equal-byte order transfers when that paired correction is bounded on the side of zero required by the observed margin. The analogous live certificate in step 4 requires simultaneous evidence on the live output perturbations. The records establish neither certificate for a real pair.

proof: |
  Step 1. Read the event schedule from the actual hooks.

  • Normal decode. `install.fsg` selects `fused_decode` at lines 338–344 by default (line 36), or calls `apply_decode` after the stock read at lines 345–353. `apply_decode` launches `_fq` with `MODE=1` at lines 299–310. In `_fq`, lines 137–146 load the eight existing FP8 pairs, propagate and re-encode the left factors, and form the read correction. Lines 147–171 merge the propagated oldest branch into history, run `_gga`, retain the seven other propagated pairs, and store the new FP8 pair. The corresponding fused operations are at lines 187–248. In read dependency order the current output sees the propagated FP8 correction and the current write in intermediate precision. It is independent of the current history reconstruction and of rounding the new pair into FP8. A write born at i can first affect a read through its enqueue rounding at i+1. It is merged into history at i+8 and that history reconstruction can first affect a read at i+9. FP16 pivots cast the full stored state and bypass the PW operations, at lines 117–118 and 203–205. FP32 format bypasses quantized storage, at lines 267–273 and 199–202.

  • Prefill end. `install.core` calls the original core at lines 357–366, then, if `md.num_prefills > 0`, calls `apply_prefill` on `md.prefill_state_indices` at lines 367–368. `apply_prefill` passes `MODE=0` at lines 289–295. `_fq` applies `_gga` to the full logical tile and zeros the non-pivot FP8 codes and scales at lines 123–128. The pivot takes the cast branch at lines 117–118, without using the queue. The outputs for the just-finished prefill were already computed. If a previously nonempty queue reaches MODE 0, its contribution is already in the logical input state. Clearing its separately stored representation does not subtract that contribution again.

  • Permitted 16K run. Neither stride nor the 128-token external chunking policy appears in these hooks. Every boundary actually dispatched as prefill for the carried slot has the previous bullet's semantics. Every genuine normal-decode call has the first bullet's semantics. A boundary with neither hook has no fq125 injection. For 16,384 scored tokens, one MODE 0 call per 128-token append gives 128 post-read events. One MODE 0 call per 16- or 32-token append within those chunks gives 1,024 or 512, respectively. These are conditional counts on the scored interval, excluding any separate initial prompt event. The one resolving check is a trace from the permitted runner logging absolute token spans, stride and chunk boundaries, slot carry or reset, prefill metadata, actual MODE or fused dispatch, and the queue scale counts before and after each event. A read mask distinguishes scored tokens from replayed context. The source alone does not select one of these schedules.

  • Widths. `_codes`, lines 45–48, and `_gga`, lines 66–97, give 2-bit levels −3, −1, 1, 3 spaced by 2rc at fixed fitted row and column scales. The generic 3- and 4-bit cases give integer levels −3 through 3 and −7 through 7, spaced by rc. The same fitting code recomputes scales and rounds them through `_half`. Crucially, `load_plan`, lines 319–324, asserts `all(x in (2, 4, 6, 8, 16, 32) for x in bl)`. The generic 3-bit formula is therefore an arithmetic case of `_gga`, with no executable 3-bit plan through this copy's loader. A 3-bit archived state plan needs a verified loader and codec version before reproduction is claimed. K3 refers to KV and does not establish state-format support.

  Step 2. Derive the permitted prefill injection.

  For a carried prefill segment after boundary a ending at j, composition of the token recurrence in A1 gives
      X_j=Φ_{j,a}L_a+Σ_{i=a+1}^j Φ_{j,i}B_i
  before the hook. Subtract the same expression starting from S_a to get X_j−S_j=Φ_{j,a}E_a. Set K_P to the head's full-state GGA reconstruction, FP16 cast, or identity according to its format. The hook stores K_P(X_j). Subtract S_j and add and subtract X_j to obtain
      E_j=Φ_{j,a}E_a+η_j,     η_j=K_P(X_j)−X_j.                 (1)
  By A3 the interior reads see the recurrence before this store. Thus η_i=0 at interior positions and ρ_i=0 throughout the segment for the codec, including at j. A2 accounts for finite kernel arithmetic separately. The sum of transported B_i has rank at most the segment length because each B_i has rank at most one and left multiplication cannot increase rank. MODE 0 encodes the full candidate X_j, which can have higher rank. There is no separate rank-one enqueue or eviction source at j.

  For normal decode retain revision 1, steps 1–2. If D_t is the sum of propagated left-factor re-encoding residuals times their retained right factors, N_t is new FP8 reconstructed write minus B_t, and Z_t is the historical candidate including the propagated eviction, then η_t=Q_b(Z_t)−Z_t+D_t+N_t and ρ_t=D_tᵀq_t. This counts the evicted branch once. Equation (1) replaces that injection only for the logged prefill events.

  Step 3. Compare the cadences.

  On shared clamped inputs and initial conditions, revision 1, Eq. (1) gives the per-head raw read difference between per-token cadence d and permitted cadence s as
      Σ_{i<t} (Φ_{t,i}(η^d_i−η^s_i))ᵀq_t + ρ^d_t−ρ^s_t.     (2)
  Use zero injection at non-events. Include any differing prompt injection in the sum or in the initial-state term. By A1–A2 apply the respective finite gated readouts and the projection to construct their exact signed traces. Let h_P=s_P^d−s_P^s. Expanding the square gives
      C_w^d(P)−C_w^s(P)=2⟨s_P^s,h_P⟩_T+‖h_P‖²_T = J_P.
      D_d=D_s+J_A−J_B,     D_c=C_w^c(A)−C_w^c(B).             (3)
  This last identity also holds for live traces on the same tokens. Equation (2) then requires additional terms for different transitions, writes, queries and gates. For D_s<0 the order survives exactly when J_A−J_B<−D_s. For D_s>0 it survives exactly when J_A−J_B>−D_s. In particular, |J_A−J_B|<|D_s| suffices.

  A stride-16 or stride-32 trace can omit per-token history injections altogether and can use a different codec input even at the boundary it shares with decode. Its queue correction can also vanish where decode uses it. Neither a count of events nor a bound on ‖Φ‖ determines the missing signed contractions in (2)–(3). Agreement between two permitted strides therefore cannot certify the deployed order without an additional bound on these sources. PACE's cadence result supplies a useful baseline under its own injection assumptions.

  Step 4. Keep the fixed-schedule result and locate the live obstruction.

  Retain revision 1, steps 3–7. At fixed reference inputs and events, one replay per eligible head-format supplies the gated vectors for every mixed plan on that trace under A1–A2. Their assembly agrees with direct clamped replay. The signed trace sums those vectors after projection and sensitivity contraction. Squaring produces within-head cross-write products and cross-head products. The layerwise definition omits the between-layer products that appear when squaring a summed layer contraction. Signed products vanish when their summed contractions vanish, for example by orthogonality of the corresponding signed traces. They can exceed the diagonal gap when the sources align coherently or cancel differently across the two plans. Revision 1, Eq. (7) gives the margin test. Eq. 8 uses coordinatewise squared residuals with squared writeback-adjoint weights on snapshots. The adjoint already includes future sensitivity. Differences from C_w also include how future reads are contracted, what source is scored, and which sensitivity is used. An Eq. 8 disagreement alone does not isolate cross terms.

  Use earlier/csx1.md's definition of f_t and its review 3 scope directly. With the known codec and matched captured inputs, f_t can be evaluated by comparing recursive and reference carry with the same queue. The archived aggregates and the additional scalar C_w do not determine those eventwise residuals. C_w can be measured without identifying f_t by executing the actual writes. Alternatively substitute clean-snapshot injections and propagate them through the same readout and signed sum. The latter loses the trajectory-dependent change in reconstruction residual and has no validated sign error bound. The head-format table evaluates all recursive events. Its reuse reduces local recurrence work from one sweep per plan to one per format, while reference capture, backward, projection and assembly still cost time. No end-to-end speedup has been measured.

  A possible live certificate is componentwise. Suppose independently verified intervals [l_{P,ℓ,t},u_{P,ℓ,t}] enclose the live signed readout s_P^L(ℓ,t) at every scored position. The image of each interval under x↦x² has minimum 0 if it contains zero and otherwise min(l²,u²), and maximum max(l²,u²). Summing these bounds gives [L_P,U_P] for C_w^L(P). If the clamped order favors A, U_A<L_B certifies the live order. For a certificate from clamped inputs, the enclosures must hold through the interacting layers and every recursive event. In particular, the event input enclosure must include the possible row and column refits, FP16 scale transitions, code thresholds, FP8 queue changes, and the actual format mask for each plan. A pivot is fixed within a plan and may differ across plans. It uses its own cast branch. Stable codes alone leave scale and reconstruction changes. A clamped distance to a threshold certifies stability only with a simultaneous bound on the perturbation of the normalized quantity compared at that threshold. Unresolved crossings require enclosing both reconstructions and propagating both possibilities.

  The supplied facts give neither the live input enclosures nor signed live output intervals. Sparse probes constrain their sampled events only. They do not bound an unsampled transition or a downstream change in inputs. The E-0152 p5 same-plan evidence motivates a control for downstream redraw and supplies no bound in these signed units. Thus the certificate above has no demonstrated usable margin. Measuring the signed live gap directly is the smaller observation for a fixed pair and schedule.

consequences:
  - "Keep Eq. 8 as the incumbent. PARK this form of rwe1 as a deployment selector. The fixed-schedule clamped construction remains available as a diagnostic. Even a successful strided pilot would need the cadence bridge in (3) for deployment."
  - "Near 7 MB the archived Eq. 8 scores around 5.1–6.4 and 28–56% accuracy spread do not determine the sign of C_w or its correction to Eq. 8. D82 versus DG82 is a 5,120-byte near-match. The recorded Eq. 8 gap D82−DG82 is −0.0507. The locked p3 verdict favors DG82 by 3.17±1.05 percentage points. That verdict gives no generic-stream cost sign."
  - "With STEPQuant, GGA and cak1 already available, the only remaining decision this construction could change is whether measured recursive signed propagation improves a held-out live plan contrast over clean signed propagation and improves selection over Eq. 8. No such change is established here."

does_not_imply:
  - "An accuracy or free-running feedback guarantee, a joint KV/state split, or additive head prices for a DP."
  - "That a held-out signed gap is caused by cross terms, by scale refitting, or by a single width. A fixed-scale rival is needed to attribute a carry effect specifically to scale refitting, as noted in earlier/csx1_review_3.md."

predictions:
  - quantity: "MODE 0 same-read codec contribution and post-event non-pivot queue occupancy"
    value: "0 and 0, respectively. Conditional event counts over 16,384 scored tokens are 128, 1,024 or 512 for the three append schedules in step 1."
    from: "derived (fq125 hook order and steps 1–2)"
    uncertainty: "Exact event semantics for the selected branch. Runner dispatch and casts must be verified."
    refuted_if: "A traced carried-slot MODE 0 event changes the already computed read or leaves nonzero queue scales, or the event count disagrees after conditioning on the recorded append schedule."
  - quantity: "Assembled minus direct clamped C_w for a held-out mixed plan"
    value: "0 under A1–A2 in matching exact arithmetic."
    from: "derived (revision 1, step 6, retained in step 4)"
    uncertainty: "The validated projection and replay arithmetic allowance for the executed kernels."
    refuted_if: "The measured discrepancy exceeds that allowance on the same inputs and event trace."
  - quantity: "Real-plan recursive-minus-clean gap and live per-token gap"
    value: "The conditional recursive-minus-clean clamped interval is [−2B_max, 2B_max]. The supplied facts support no numerical live interval or real-plan sign."
    from: "derived (revision 1, step 7, and Eq. (3)); no constants fitted"
    uncertainty: "B_max, the signed traces and the paired live and cadence corrections are unmeasured. There is no held-out real-plan C_w prediction in this revision."
    refuted_if: "For the clamped contrast, an observed discrepancy exceeds the validated ceiling on the same trace. A live sign claim requires a numerical forecast frozen before the live run."
  - quantity: "Archived 2K Eq. 8 gap D82−DG82"
    value: "0.1203−0.1710 = −0.0507 in archived score units."
    from: "derived (facts/E-0153-p2.md §6)"
    uncertainty: "Recorded snapshot scores at 2K. The 16K Eq. 8 gap is unmeasured."
    refuted_if: "Reapplying the same locked table to the same archived hashes fails to reproduce the recorded difference."

rival:
  model: "PW-aligned clean-snapshot propagation with the same nonlinear readout and aggregation, plus the 2K and 16K Eq. 8 rank baselines and the long-memory width rule."
  predictions: "The clean model freezes D_0=‖s_A^0‖²_T−‖s_B^0‖²_T for the same plans and stream, using reference carry at each logged write. At MODE 0 use K_P(S_j)−S_j as the clean injection. The 2K Eq. 8 value on D82/DG82 is −0.0507. The long-memory rule also favors D82 there. The clean gap and 16K Eq. 8 order require capture."
  diverges_at: "The recursive and clean traces differ only through the evaluated write mechanism when the propagation, queue policy, readout, and sensitivities are held fixed. Where their frozen gap predictions differ, the midpoint test in Design adjudicates them on the same live contrast."

design:
  choice: "none — the table reduces to direct clamped replay at fixed events. There is no deployment allocation rule supported by the current evidence."
  differs_from_incumbent: "The diagnostic measures signed accumulated replay readouts with generic-text sensitivity. Eq. 8 remains the allocation rule."
  deciding_test: |
    Smallest same-cadence observation if the dispatch smoke qualifies. Use the untouched archived P50D7/P50DG7 plans as candidate arms. Verify identical K3, executable format hashes and exact packed state bytes including pivot, scale and queue storage before calling them an equal-byte pair. If this pair fails, use the first reproducible exact-byte pair by plan hash in the locked p4 pool, without inspecting accuracy or C_w to pick it. Reserve a third executable plan by the same rule. If the pool supplies no such pair, the equal-byte pilot is unavailable. D82/DG82 remains a labeled near-match diagnostic.

    Use one held-out generic 16,384-token stream, one permitted stride, the prescribed 128-token chunks, and the observed events and read mask. Freeze the recursive clamped gap D_c, clean signed gap D_0, and both Eq. 8 ranks before seeing live outputs. A numerical freeze is pending the reference capture. If the recursive and clean forecasts are indistinguishable at pilot precision, the pilot cannot test the added write mechanism. Use identical tokens, W4, K3, codec, cadence and batch for the two live arms. Repeat the same execution path. Qualify a same-plan rounding perturbation preserving those inputs and operations by checking its location, downstream redraw and lack of systematic shift, and estimate its spread for the same signed gap. An unqualified control leaves the live ordering unresolved.

    Compare the paired live gap D_L with zero for order, and with the midpoint of D_c and D_0 for forecast error. The recursive prediction is closer in absolute error exactly when (D_c−D_0)(2D_L−D_c−D_0)>0, by subtracting the squared errors. Require the paired interval and arithmetic allowance to resolve the relevant boundary. A resolved live reversal rejects clamped ordering on this stream. A resolved win over clean with preserved order earns the reserved-plan check at the observed cadence. The same test compares the observed sign with the frozen Eq. 8 ranks. The archive and any fresh benchmark verdict come later. The decision review's 1–3 GPU-h is an estimate within the recorded 7.7 GPU-h balance. Actual cost and attainable precision are unmeasured. This observation does not settle deployed per-token order under D-144.

obligations:
  - what: "A1–A3 and exact packed byte match"
    check: "One permitted dispatch smoke, mixed-format reconstruction and plan ledger check, including a separate loader check for any 3-bit state plan."
    outcomes: "Validated carry and events fix the scope of Eq. (1). An alternate or resetting path changes the recurrence episode. Unsupported formats or unequal bytes exclude that pair from the exact-byte pilot."
  - what: "J_A−J_B at deployed cadence"
    check: "A validated paired bound using actual deployed source evidence, or a matched common-stream observation under authorization."
    outcomes: "A bound clearing the margin in Eq. (3) certifies the pair. A resolved opposite sign defeats transfer. Permitted-cadence agreement alone leaves it open."
  - what: "D_c, D_0, live gap precision, arithmetic allowance and timing"
    check: "Timed same-cadence pilot with the repeats and qualified rounding control in Design."
    outcomes: "A resolved recursive win supports confirmation on the reserved plan. A resolved reversal rejects the transfer on the measured contrast. Overlapping intervals leave the decision open. Equal output with unmeasured total savings leaves C_w a replay measurement."
  - what: "Local sensitivity and signed source products"
    check: "On the same captured deltas, compare token-local and total adjoints, and use revision 1, Eq. (7) to score the diagonal, temporal and head contributions. Evaluate the clean and recursive sources on the same events."
    outcomes: "A reversed order under the adjoint substitution limits the local score's scope. A signed product that clears the diagonal margin identifies a reversal in the measured decomposition. A clean-versus-recursive difference alone does not distinguish code changes from scale refits."
```