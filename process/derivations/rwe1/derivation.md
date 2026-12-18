```derivation
status: "derive"

framing: >-
  refined: On generic 16K streams at fixed W4 and K3, what signed readout cost can be computed exactly from a shared reference trajectory, which changes relative to Eq. 8 can reverse an equal-byte ordering, and which additional observations are needed to establish that ordering on the live trajectory?
  The premise that Eq. 8 sometimes disagrees with archived accuracy is supported by E-0153. The premise that accumulated write errors explain those disagreements remains unproved. Answers (a) and (b) are not exhaustive. A reversal can arise from the gradient definition, finite readout, queue arithmetic or carry dependence even without cross-source products. Agreement in rank can hold without proportional costs. A real improvement can fall below the archive's resolving power. Different pairs can exhibit different cases. Keep the agreed live C_w target and distinguish its clamped calculation throughout. The fixed-K3 scope serves the state comparison within the joint allocation problem. It cannot determine the joint KV and state split.

feasibility:
  nearest: >-
    [STEPQuant v2, Proposition 1, Eq. 5 and Appendix A](https://arxiv.org/html/2609.38169v2) gives the identical-input recurrence and the read of the previously accumulated error.
    [GGA, §4.2, Appendix B.3 and Algorithm 1](https://arxiv.org/html/2610.39931v1) gives the writeback adjoint, full-sequence loss calibration, diagonal snapshot objective and finite-precision PW update.
    [Low-Bit Recurrent States in Hybrid Language Models, Proposition 1](https://arxiv.org/abs/2609.30950) already weights accumulated readout distortion by an observability Gramian under its transition and noise assumptions. Its distortion model is a stronger prior than one-step reconstruction error.
    The window-corrected Fisher analysis [arXiv:2612.12939, §§3.3–3.4](https://arxiv.org/abs/2612.12939), summarized in literature/frontier.md row 8, addresses calibration truncation under restrictions on interactions. It motivates a matched-horizon rival. None of these results establishes the ranking of the archived 2–4-bit mixed plans on this target.
  adds: >-
    earlier/cak1.md steps 4, 5 and 8 already contain the signed accumulation terms, coherent versus alternating examples and perturbation-margin argument. earlier/stc1.md step 11 separates a writeback adjoint from the current read. earlier/csx1.md §4 defines the carry-dependent residual. The addition here is a reusable table indexed by individual head, format and read, built with the actual PW dependencies, together with a decomposition that distinguishes changing the gradient from changing the quadratic contraction. The table evaluates the clamped finite-readout objective for mixed plans. The live objective remains a separate measurement without a transfer result.
  forecast_vs_rival: >-
    The strongest mechanistic rival propagates PW-aligned clean-snapshot injections with the same nonlinear readout and signed aggregation. On any fixed trace the proposed table predicts zero discrepancy from a direct clamped mixed-plan replay in exact separable arithmetic. The clean rival predicts a discrepancy determined by the signed difference of its trace from the table, given explicitly in step 7. Before either trace is measured the admissible discrepancy includes zero and both signs. Step 7 gives a finite conditional range from observable trace norms and a readout ceiling. No defensible strictly positive separation in C_w units follows from the supplied facts. The held-out clamped test can nevertheless distinguish the calculations whenever their computed separation exceeds matched arithmetic and repeat uncertainty. For live C_w neither calculation has a validated numerical error range. For archived accuracy ranking E-0153-p3 gives a detectable Spearman gain of approximately 0.26 over 0.639, with approximately 0.346 available to the simulated ceiling. This permits a strong confirmation or refutation and leaves moderate gains unresolved.
  inputs:
    - what: "Individual head formats, K3 layout, persistent bytes, fixed pair membership and builder labels"
      source: "facts/E-0153-p1.md and facts/E-0153-p3.md §§1–2. Use the locked plan definitions referenced there."
    - what: "Archived Eq. 8 2K and long-memory rankings, 9 MB costs and verdicts"
      source: "facts/E-0153-p2.md §6 and facts/E-0153-p3.md §2"
    - what: "Reference q, k, v, retention and update gates, output gates, raw reads, initial states, projection blocks and cache phases"
      source: "check: one instrumented generic FP32-state W4/K3 forward through the intended cache path"
    - what: "Token-local and sequence-loss gradients at the gated projected output"
      source: "check: diagonal-in-token reference backward and ordinary uncut backward on the same stream, verified against individual token losses"
    - what: "Actual and clean signed head traces, finite projection discrepancies, the two paired gaps and their separation"
      source: "check: clamped all-head format sweeps and a PW-aligned clean-history sweep on the shared reference inputs"
    - what: "Eq. 8 16K table with its own reference and correctly matched writeback adjoints"
      source: "check: generic 16K calibration with the same fixed W4/K3 setting, documented snapshot schedule and summed-loss backward"
    - what: "Timing, duplicate precision, document variance and live transfer"
      source: "check: timed clamped and live teacher-forced pilot on independent generic streams, matched same-plan repeats and a qualified redraw control"
    - what: "A universal sign or nonzero lower bound on the gain from incoming-error-dependent writes"
      source: "not observable from the archived summaries. The conditional comparison requires the signed counterfactual replay."
  held_out: >-
    Freeze the p3 lock of 22 participating plans and 211 near-equal-byte K3 pairs. Reserve intact plans outside the implementation pilot and independent generic documents for testing the replay predictions. Retain the 45-pair builder-exclusion analysis as a secondary sensitivity analysis. Keep the three 9 MB plans separate. The archived grades are a retrodiction resource whose incumbent results are already known. No benchmark items enter calibration. Fresh paired verdict items are required for a prospective allocation claim.
  precision_needed: >-
    For a paired forecast separation d in cost units, a conservative discrimination target is an arithmetic allowance plus a paired interval half-width below |d|/2. For a sign the interval must exclude zero. Estimate uncertainty by independent document and execution replicates, preserving the pairing. The available JSD and accuracy standard errors cannot supply a C_w standard error. E-0153-p3 §3 estimates detection rates of 0.23, 0.53 and 0.90 at gains of 0.16, 0.21 and 0.26 respectively in its simulation. Use the plan bootstrap for ranking. A point estimate around 0.90 is the scale of improvement the archive can reliably confirm against its recorded 2K incumbent.
  blocked_by: >-
    No missing input blocks the conditional clamped theorem. A numerical real-plan forecast and any general live-order transfer are blocked by missing signed traces and repeat precision. The cheapest check is one instrumented stream, format sweeps for the pilot plans, direct mixed-plan clamped replays, and paired live repeats. A resolved clean-versus-table difference warrants a held-out mechanism test. An unresolved difference supplies no evidence for the added mechanism. A resolved live reversal rejects use of the clamped ranking on that contrast. A failed timing comparison leaves C_w as a replay measurement.

model: |
  Revision answers, before the derivation.

  R1. Fixed at step 4. Define K_loc and K_full separately. The full-loss writeback weight uses K_full. The local score omits future-token paths. Report both contractions on the same read traces.

  R2. Fixed at steps 6–7. Remove the former A3 transfer premise. Certify clamped order only. A live replay of a plan measures its live cost and cannot serve as a cheap advance certificate for that same plan. Transfer to other plans stands open.

  R3. Fixed at step 7. Use the difference of square roots and the sum of trace-norm error allowances. The previous squared-cost bound remains a valid magnitude bound.

  R4. Fixed in feasibility and steps 2–4 and 7. Credit cak1 steps 4, 5 and 8 for the signed products, coherence example and margin reasoning. The claimed addition is the format-indexed PW replay and its matched comparison.

  R5. Fixed at step 6. Remove sparse sampling. Prove the conditions under which one clamped all-head sweep per distinct format suffices and state the implementation checks it still needs.

  R6. Fixed in Design. Include an unresolved verdict, the measured power of the locked comparison and a conditional estimate of the additional plan count.

  Open assumption on live transfer stands. E-0152-p5 reports shared downstream redraw and a net JSD change around 4–9% of the movement. This is evidence against assuming small transferred errors. It supplies no numerical bound for C_w.

  Open assumption on token-local sensitivity stands. A second uncut backward tests its effect on rankings. No proof equates the two gradients.

  Open assumption on the size of head and time products stands. Compute their signed contributions separately at fixed gradient and residual sources.

  Open assumption on the usefulness of carry dependence stands. The clean-versus-replayed comparison isolates its integrated effect when arithmetic and queue conventions are matched.

  Open assumptions on kernel timing and head separability are explicit in A1–A2. The executable archive kernel is not supplied here. Published PW timing and the implementation descriptions in E-0153-p3 §4 support a conditional derivation, with a required kernel correspondence test.

  Predictive readiness remains limited. There is no observed real-plan C_w value, paired variance, clean gap or 16K Eq. 8 table in the supplied facts. The numerical checks below distinguish algebraic predictions, resource predictions, archival observations and judgments.

  Objects.

  Let T=16,384 scored token positions on a frozen generic-text stream, supplying the next-token label for each scored position. If the stored stream contains only T tokens, score its T−1 available next-token losses and replace T consistently by that count. Preserve the 128-token execution blocks and record the blockwise costs. A token index in a recurrence denotes a mathematical cache event within the prescribed execution protocol. This requires no stride-1 calibration runs.

  Hold the Qwen3.5-4B W4 weights, K3 KV plan, tokens, initial prompt, execution phases and cache protocol fixed. A plan P selects b_h for each individual recurrent head h. Report effective state bits as 8M(P)/(768·128²), using actual persistent bytes M including codes, scales, pivots, padding, reserved queues and the metadata included by the archive. The primary theorem compares exactly equal M. The p3 lock permits a 0.2% tolerance, which is a separate empirical comparison.

  At layer ℓ and token t let y^r_{ℓ,t} be the gated, projected recurrent output on the FP32-state reference. Let y^L(P) use the plan's actual inputs on the same forced tokens. Let y^c(P) hold each recurrent layer's inputs, output gate and reference cache schedule fixed while replaying the plan's state. Set δ^x=y^x−y^r for x in {L,c}.

  Write ℓ_t for the next-token cross-entropy, evaluated on the reference, and define
    g^loc_{ℓ,t}=∂ℓ_t/∂y^r_{ℓ,t},
    g^full_{ℓ,t}=∂(Σ_τ ℓ_τ)/∂y^r_{ℓ,t}
                 =g^loc_{ℓ,t}+Σ_{τ>t}∂ℓ_τ/∂y^r_{ℓ,t}.
  Causality eliminates earlier losses from the second expression.

  Define the trace inner product ⟨a,b⟩_T=T⁻¹Σ_{ℓ,t}a_{ℓ,t}b_{ℓ,t} and its vector-valued analogue using Euclidean products. Write
    s^{x,j}_{ℓ,t}(P)=(g^j_{ℓ,t})ᵀδ^x_{ℓ,t}(P),
    C_w^x(P)=‖s^{x,loc}(P)‖_T²,
    C_full^x(P)=‖s^{x,full}(P)‖_T²,
    C^x(P)=‖δ^x(P)‖_T².
  C_w^L is the agreed target. C_w^c is the shared-trace calculation. C_full is a gradient diagnostic and C is the frozen unweighted control. For multiple streams use the arithmetic mean of costs with the same stream weights in all arms.

  For a head, states have key rows and value columns. With reference inputs write
    A_t=γ_t(I−β_t k_t k_tᵀ),   B_t=β_t k_t v_tᵀ,
    S_t=A_t S_{t−1}+B_t
  in real arithmetic. Record actual reference arithmetic separately. Let L_t be the logical reconstructed plan state after storage, comprising old matrix O_t and the sum of its decoded queue branches. Write F_h(r,z) for the head's gated normalization of raw read r with output gate z, and P_h for its fixed output projection column block.

assumptions:
  - id: A1
    statement: >-
      At fixed inputs, initial states, formats and cache events, each head's historical update, PW queue update and gated normalization depend only on that head's own state and format. The output projection is a fixed linear map in real arithmetic. A format includes every discrete codec choice affecting the head, including pivot status and queue policy.
    basis: >-
      GGA Algorithm 1 operates on a single head. The model has individual state heads, and the stated deployment path applies gated normalization before output projection. A global plan dispatch or shared activation quantizer can introduce implementation dependencies that need checking.
    check: >-
      Reassemble two mixed-width layers from format sweeps at prefill, first decode, first eviction and both sides of a 128-token boundary. Compare raw reads, queue phases, gated vectors and projected outputs. A format-dependent discrepancy requires refining the format key or evaluating the coupled operation explicitly.
  - id: A2
    statement: >-
      The replay follows the executed old-state, FP8 and pivot update order. Any deviation from the real-arithmetic equations, including reconstruction, reference rounding, casts and projection reduction, is retained as an explicit residual or covered by a valid trace-norm allowance. The smooth real-valued normalization used for the source expansion has positive RMS epsilon. Discrete arithmetic is evaluated directly or assigned a separate residual.
    basis: >-
      Algorithm 1 and E-0153-p3 §4 describe the PW correction and storage events. E-0148-p1 demonstrates that even nearly exact reconstructed codes can coexist with a nonzero scale-rounding discrepancy.
    check: >-
      Compare against the intended kernel on the same mixed-width inputs and compare exact nonlinear readout with the computed reconstruction. Excess discrepancy invalidates that bound or path correspondence. A large read difference precludes relying on an unverified reference Jacobian approximation.
  - id: A3
    statement: >-
      For population uncertainty, evaluation documents are independent sampling units from the stated generic distribution or are grouped into independent source clusters. All paired arms share document selection. Same-plan perturbations used as a redraw null preserve the intended marginal score and have comparable location and downstream extent of perturbation.
    basis: >-
      Shared tokens remove a major source of variation. E-0152-p5 and facts/codex_discussion_5.md show why ordinary deterministic repeats alone do not establish redraw variability.
    check: >-
      Keep exact repeats and controlled arithmetic perturbations separate. Check the perturbation's mean shift, first affected layer, downstream movement and execution shape. If the null fails qualification, report exact reproducibility only and leave the affected live contrast unresolved. Cluster correlated documents before population inference.
  - id: A4
    statement: >-
      The reported reference gradients use a causal computational graph with the same reference forward values and the declared backward convention for any discrete operations. A same-token backward retains all dependencies at the token, including current-token recurrent and KV uses.
    basis: >-
      The decoder is causal. Appendix B.3 of GGA explicitly specifies the summed cross-entropy and the rounding convention for its PW calibration.
    check: >-
      On a short reference slice compare the diagonal-in-token backward against separately differentiated token losses and the uncut backward against the sum of those gradients over losses. A mismatch requires correcting the graph before interpreting any gradient comparison.

statement: |
  Under A1–A2, on fixed reference inputs and cache events, each requested head-format trajectory can be computed once. The selected gated head vectors reconstruct the clamped mixed-plan output with the actual projection operation. For a linear projection evaluated in real arithmetic the clamped weighted cost is exactly
    C_w^c(P)=T⁻¹Σ_{ℓ,t}(Σ_{h∈ℓ} a^loc_{h,t}(b_h))²,
    a^j_{h,t}(b)=(g^j_{ℓ,t})ᵀP_h[F_h(r^b_{h,t},z_{h,t})−F_h(r^r_{h,t},z_{h,t})].
  An explicit projected arithmetic residual enters the inner sum when required. Under A4 replacing loc by full gives the matched gradient diagnostic.

  For R distinct requested deployment formats, R clamped all-head sweeps suffice whenever every format can be evaluated for every relevant head independently. A masked sweep for each format suffices when format eligibility varies by head. This is a count of local state sweeps. It does not assert that R ordinary end-to-end quantized network passes produce the table.

  Let G(P) be the fixed Eq. 8 score, smaller preferred. Let Ĉ_P be a clamped table calculation with a valid signed trace error bound ε_P relative to direct clamped replay. If M(A)=M(B), G(A)<G(B), and
    √Ĉ_A−√Ĉ_B > ε_A+ε_B,
  then C_w^c(A)>C_w^c(B). The same assertion with the labels interchanged covers the opposite reversal. With exact arithmetic this reduces to the strict disagreement of the two orderings.

  A reversal attributable to within-layer source products requires a further controlled comparison holding gradients, diagonal weights, source trajectories and readout convention fixed. Step 4 gives that test. The theorem supplies no live-plan transfer guarantee, no universal direction for a 2-, 3- or 4-bit change, and no archive-wide proportionality to Eq. 8.

proof: |
  Step 1. Read and storage order.

  Suppress the head index. Let the incoming queue contain up to m=8 decoded pairs (p_j,v_j). In the published PW dependencies, propagate and re-encode each existing left factor,
    R_{j,t}=R_FP8(A_t p_j).
  Keep its decoded value factor fixed. The real-valued matrix producing the current read is
    W_t=A_t O_{t−1}+Σ_{j in incoming queue}R_{j,t}v_jᵀ+B_t,
    r_t^b=W_tᵀq_t.
  The current B_t uses the unqueued temporary vectors. Include the oldest branch in this read even when the queue is full.

  Put I_t=1 if the incoming queue is full and 0 otherwise. With o the oldest branch when present, the old-state codec input is
    Z_t=A_t O_{t−1}+I_t R_{o,t}v_oᵀ.
  Store O_t=Q_b(Z_t). Remove the oldest propagated branch exactly when I_t=1, retain the other propagated branches and append the scaled-FP8 reconstruction of (β_t k_t,v_t). The appendix's enqueue and old-state store have independent inputs after the merge. Their physical instruction order does not change this dependency.

  A branch born at i contributes its unencoded current write at i. With uninterrupted decode and initially empty slots it contributes as an existing branch at i+1 through i+8 and is merged after the read at i+8. Its merged old-state codec residual can first affect the read at i+9. Existing historical state is requantized at every executed old-state write, including steps before the first eviction. There is no eight-step delay on all historical errors.

  Prefill follows the base path with the selected boundary store and an empty decode queue. A pivot reads its full-state candidate and then casts it to FP16 without PW. FP32 reference heads retain their reference path. For a cache path with additional boundary events use the actual events in the recurrence.

  These dependencies follow from [GGA Appendix B, Eq. 24 and Algorithm 1, lines 11–23](https://arxiv.org/html/2610.39931v1). E-0153-p3 §4 identifies fq125's prefill and decode hooks, including the read correction. A2 is needed to identify the equations with the deployed arithmetic. In particular, a fused implementation can form a base read from a full candidate and apply the propagated FP8 correction separately, with intermediate casts.

  Step 2. Source propagation on fixed inputs.

  Set E_t=L_t−S_t. Define, using the actual stored and read values,
    η_t=E_t−A_tE_{t−1},
    ρ_t=r_t^b−r_t^r−(A_tE_{t−1})ᵀq_t.
  These are exact residual definitions for the clamped calculation.

  In the real-valued assembly of step 1 let
    D_t=Σ_j(R_{j,t}−A_t p_j)v_jᵀ,
    N_t=R_FP8(β_t k_t)R_FP8(v_t)ᵀ−B_t,
    e_t^b=Q_b(Z_t)−Z_t.
  Summing the stored old matrix and all retained queue terms counts the evicted branch once. Hence
    L_t=A_tL_{t−1}+B_t+D_t+N_t+e_t^b.
  Subtract the reference update to obtain
    η_t=e_t^b+D_t+N_t,    ρ_t=D_tᵀq_t.
  The implementation adds the corresponding storage and read arithmetic residuals from A2. On a pivot only the relevant cast and implementation terms remain.

  Thus re-encoding an incoming branch can affect this same read. The new-pair encoding and current historical codec residual first affect subsequent reads.

  Define Φ_{t,i}=A_tA_{t−1}⋯A_{i+1} for i<t and Φ_{i,i}=I. Repeated substitution into the definition of η gives
    A_tE_{t−1}=Φ_{t,0}E_0+Σ_{1≤i<t}Φ_{t,i}η_i,
    r_t^b−r_t^r=(Φ_{t,0}E_0)ᵀq_t+Σ_{1≤i<t}(Φ_{t,i}η_i)ᵀq_t+ρ_t.       (1)
  E_0 includes the prompt-boundary error. Equation (1) is the identical-input propagation of STEPQuant Proposition 1 and Appendix A with explicit PW sources. The read-before-write adjoint distinction is also in earlier/stc1.md step 11.

  When 0≤β_t‖k_t‖²≤2 and 0≤γ_t≤1, the key update has eigenvalues 1 and 1−β_t‖k_t‖². Symmetry and submultiplicativity give
    ‖Φ_{t,i}‖₂≤∏_{j=i+1}^tγ_j.
  This bound controls attenuation of a fixed injection. It gives no contraction guarantee for the nonlinear map generating the next injection from its input.

  Step 3. Finite readout and source products.

  By A1 the clamped output difference in real arithmetic is
    δ^c_{ℓ,t}=Σ_{h∈ℓ}P_h ΔF_{h,t},
    ΔF_{h,t}=F_h(r^b_{h,t},z_{h,t})−F_h(r^r_{h,t},z_{h,t}).
  Retain a separate vector residual for finite projection arithmetic under A2. Contracting this equality with g^loc proves the formula in the statement. Direct evaluation of ΔF avoids a small-error assumption even for a growing state.

  To assign signed contributions to writes, put d=r^b−r^r. At fixed z and positive normalization epsilon the fundamental theorem of calculus gives
    ΔF=J̄d,    J̄=∫₀¹J_F(r^r+u d,z)du.
  For r/s with s=(‖r‖²/d_v+ε_RMS)^(1/2), differentiation gives
    J_RMS=I/s−rrᵀ/(d_v s³).
  Apply the model's actual affine normalization and output gate in their execution order. Discrete casts are separate residuals under A2. The same finite-path J̄ multiplies every term of (1) for that head and read. Consequently their signed sum reproduces the finite readout difference. J̄ depends on the evaluated trajectory. A reference Jacobian alone gives a linear approximation whose error requires checking.

  Denote the projected contribution from source i of head h by u_{h,i,t}. Include the initial state, direct queue effect and arithmetic terms in the source accounting. For a time decomposition combine contributions associated with one event before squaring, with labels for storage and direct effects retained when necessary. Let a_{h,t}=Σ_i u_{h,i,t}. With head indices restricted to one layer,
    (Σ_h a_{h,t})²
      =Σ_{h,i}u_{h,i,t}²
       +2Σ_hΣ_{i<j}u_{h,i,t}u_{h,j,t}
       +2Σ_{h<h'}a_{h,t}a_{h',t}.                                 (2)
  If projection arithmetic is shared across heads, include its scalar residual as an extra summand with its own products. Do not assign it to an arbitrary individual head.

  The second term measures within-head source interaction and the third measures between-head interaction. A further coordinate decomposition of an injection introduces its within-write coordinate products. The target sums squares over layers. Squaring the sum of all layer projections would add 2Σ_{ℓ<k}s_{ℓ,t}s_{k,t}. Even that expression would require a separate linearization argument to describe a network loss change.

  On the common time support two groups contribute 2⟨u,v⟩_T=2‖u‖_T‖v‖_T cosθ. Their expected cross term vanishes if the projected cross moment is zero. Conditional independence alone is insufficient with nonzero means. Their realized importance depends on signed sums relative to the diagonal and, for plan choice, relative to the diagonal gap. For n coherent equal-norm groups the square is n times the diagonal. Equal opposite groups can cancel completely. These are applications of earlier/cak1.md steps 4–5.

  Step 4. Separate the sensitivity and quadratic contractions.

  First freeze a common reference, PW schedule, time horizon, snapshot support and linearized head readout solely to compare operators. Let E_c denote the matrix basis element for coordinate c of an old-state write at i in head h. Put
    H_{t,i,c}=P_h J^r_{F,h,t}(Φ_{t,i}E_c)ᵀq_t   for t>i,
    H_{t,i,c}=0                                 for t≤i,
    K^loc_{t,i,c}=(g^loc_{ℓ,t})ᵀH_{t,i,c},
    K^full_{t,i,c}=(g^full_{ℓ,t})ᵀH_{t,i,c}.
  H is the fixed-input derivative of the readout with respect to that write. If the reference has a different declared derivative through a storage operation, use that derivative in Φ for the corresponding adjoint. The published PW calibration specifies an identity STE for the relevant roundings.

  By the chain rule and A4,
    K^full_{t,i,c}−K^loc_{t,i,c}
       =Σ_{τ>t}(∂ℓ_τ/∂y^r_{ℓ,t})ᵀH_{t,i,c}.                       (3)
  The full-loss sensitivity at the recurrent read can propagate through higher-layer future KV and recurrent uses. For each write coordinate the summed-loss writeback adjoint is
    G^wb_{i,c}=Σ_{t>i}K^full_{t,i,c}.                              (4)
  Here H propagates the state perturbation to reads holding that layer's inputs fixed. The downstream derivative is already in g^full. This avoids including a second copy of the same downstream paths. Equation (4) uses the post-read writeback adjoint of earlier/stc1.md step 11.

  For residuals r_{i,c}, the local linear score at a layer has blocks
    B^loc_{ic,jd}=T⁻¹Σ_t K^loc_{t,i,c}K^loc_{t,j,d},
    C_lin^loc=Σ_{ic,jd}r_{i,c}B^loc_{ic,jd}r_{j,d}.                 (5)
  Indices can belong to different heads of that layer. The matched full-gradient diagnostic replaces both K factors by K^full.

  GGA Eq. 8 instead assigns each candidate clean snapshot residual r^0_{i,c}(b) the diagonal cost
    G_h(b)=(2N_h)⁻¹Σ_{i in snapshots}Σ_c
              [r^0_{i,c}(b)]² [Σ_{t>i}K^full_{t,i,c}]².             (6)
  Evaluate (6) on the reference used by that Eq. 8 calibration. Its original readout gradient can equivalently be obtained by pulling the projected-output gradient back through the reference gated normalization and projection. Appendix B.3 specifies summed sequence losses, candidate snapshot pairing, common positive cost rescaling, and a PW calibration using FP32 old history and scaled FP8 recent branches. The PW reference need not equal the all-FP32-state reference of C_w. The matched comparison removes that discrepancy first. The archived 2K score also has its own horizon and sampling.

  Equations (3)–(6) identify several distinct differences.

  • Eq. 8 discards products between distinct injected coordinates, write events and heads. Its square of an aggregate adjoint retains cross-read products for the same injected coordinate.

  • C_w sums squares at individual reads with the token-local gradient. It omits the future-token paths in (3) and the cross-read products in the aggregate adjoint. C_full restores (3) while retaining the same-read contraction.

  • The live and clamped finite scores can include repeated carry-dependent injections, queue errors and nonlinear output changes absent from the candidate historical snapshot. Distinct reference schedules, snapshot frequencies, normalizations and calibration horizons can change the comparison further.

  For example, let the sole affected read have zero sensitivity to its own loss and unit sensitivity to the next loss through higher-layer KV. Then K_loc=0 and K_full=1 at that read. A unit injected coordinate costs zero in (5) and 1/(2N_h) in (6). A reversal can therefore result from excluding future sensitivity even with one injection.

  For controlled attribution form the following costs at each gradient j on the same source trace and finite readout convention. Let B_j be the summed event diagonal in (2), W_j the within-head off-diagonal sum, and H_j the cross-head sum. Include shared arithmetic terms explicitly or evaluate the real projection for this decomposition. Write ΔX=X(A)−X(B).
    ΔC_j=ΔB_j+ΔW_j+ΔH_j.                                        (7)
  When G(A)<G(B), ΔB_loc<0 and ΔW_loc+ΔH_loc>−ΔB_loc, the same-read source products reverse the diagonal ordering into the opposite Eq. 8 ordering. Comparing B_loc+W_loc with the full score isolates the head contribution. Comparing B_loc with B_loc+W_loc isolates temporal accumulation. Repeating at full sensitivity tests whether the reversal survives the gradient substitution. A difference in gradient alone can be checked by holding the signed δ fixed and replacing g. Repeating with clean residuals tests carry dependence.

  To isolate the coordinate and time-of-read contractions behind Eq. 8 itself, additionally compute (5) on the same sampled r^0 with K_full, then its coordinate diagonal, then (6), retaining each normalization. These controlled substitutions make no assertion of a unique additive causal attribution when several mechanisms interact.

  Proportionality over plan differences follows under sufficiently restrictive conditions. For example, use matched residuals and sampling, zero relevant source products, and diagonal weights in (5) proportional by a common positive constant to those in (6). Common plan-independent contributions may then cancel in differences. Vanishing write products by itself proves none of the required gradient or diagonal equalities.

  Step 5. Width cases and what the cost identifies.

  Use the finite difference f_t already defined in earlier/csx1.md §4 at matched input, queue and arithmetic. The old-state comparison must use the merge input at the actual PW phase. The archived codec description uses
    2 bits   {−3,−1,1,3}, group-32 row scaling,
    3 bits   {−3,−2,−1,0,1,2,3}, full-row scaling,
    4 bits   {−7,…,7}, full-row scaling.
  Row scaling, initial column estimation, column refitting and stored-scale precision are part of the codec. A generic uniform-grid formula with one fixed global scale does not specify it.

  At a coordinate with incoming displacement e, let reconstructed values be rcz and r'c'z' on the two matched codec evaluations, with positive row and column scales and signed code z. Applying the existing csx1 definition gives the coordinate effect r'c'z'−rcz−e, with any reconstruction arithmetic included consistently. The following cases use that definition.

  • An unchanged reconstruction gives −e at all three widths.
  • With frozen scales a code change gives rc(z'−z)−e. An adjacent crossing changes the reconstruction by signed magnitude 2rc at 2 bits and rc at 3 or 4 bits. Multiple crossings and saturation use the actual difference of the endpoint codes.
  • With frozen code a scale change gives (r'c'−rc)z−e. At 3 or 4 bits a common zero code removes the scale contribution. Two-bit codes have no zero level.
  • With simultaneous changes the signed reconstruction difference includes both scale and code changes. Its projected contribution has no width-only sign. FP16 scale rounding can also move the result across a decision boundary.

  These are local conditional sizes. The finite output effect uses (1) and the finite readout of step 3. The ratio 8,831 for the single 2-bit growth head in E-0148-p1 makes an unverified small-read perturbation assumption especially unsuitable. That state norm does not determine a gated output norm or its projection onto g.

  A replay on the actual carry includes f_t implicitly. No second evaluation is required to evaluate C_w on a given trajectory. Identifying f_t separately requires the counterfactual clean carry at the same queue phase. Even the signed output sequence admits an exogenous injection sequence equal to the observed realized injections. Squaring that sequence removes further information. Thus changing the target does not resolve the csx1 identification problem. The zero lockable 7 MB disagreements in the earlier csx1 review also supply no new validation set for that mechanism.

  Construct the clean rival with an FP32 old history following the same forced PW schedule, including the matched decoded queue. At each merge evaluate the candidate codec on the clean historical input and use its residual as an exogenous injection. Propagate these injections with (1), retaining the matched queue and direct terms, then evaluate the same finite gated readout. This is a signed, time-accumulating rival. It omits the change of old-state residual with carry and any explicitly excluded carry-dependent implementation arithmetic. No independent-noise assumption is needed.

  Step 6. Shared computation and its cost.

  Consider a format w evaluated at all eligible heads, with reference activations supplied at every layer. At the prompt boundary a head's reconstructed state and queue agree with its state in any mixed plan selecting w there, by A1–A2. Suppose they agree at the beginning of an event. Their q,k,v, gates, queue phase, dispatch semantics and format are identical. The update in step 1 therefore gives identical raw read, next old state and queue. Induction proves the equality at every event. Fixed headwise normalization gives identical gated vectors. Selecting the required vector for each head and applying the plan's projection reconstructs its clamped output.

  This establishes the all-head sweep claim under the stated assumptions. One sweep for each of 2, 3 and 4 bits covers that restricted integer set. FP16 pivots require a separate format when requested. Additional archived widths or distinct implementations require their own entries. An FP32 reference contribution is zero when the path agrees exactly.

  An ordinary all-2-bit or all-4-bit network forward changes later-layer inputs. It fails the induction hypothesis. The required sweeps are locally clamped replays. The fq125 per-process global plan and absence of a multi-plan 16K script reported in E-0153-p3 §4 mean that this operation still needs implementation verification. A uniform all-head format sweep is an efficient sufficient construction. It does not require that the uniform allocation itself be budget-feasible or deployed as a candidate.

  Let H=768, R the number of distinct formats and U=Σ_h|{b_h(P): P evaluated}|≤RH. The local state work is U head trajectories versus PH for P direct clamped plans. One can fill U entries in R masked format sweeps. For the linear projection use precomputed P_hᵀg^j and store a^j_{h,t}(w). Each scalar table takes O(TU) memory and a plan reduction takes O(TH). A Gram matrix per layer over its head-format columns is another exact representation of this real-arithmetic quadratic score.

  Exact finite projection reconstruction or the vector control can require storing or streaming the gated head vectors and executing the projection for each assembled plan. A shared projection quantizer or finite reduction generally prevents the scalar sum alone from being bitwise exact. Its cost must enter timing. Full activation capture, clean-history evaluation and both gradient calculations also have nonzero cost.

  At T=16,384 a dense FP32 scalar table for one gradient and one format contains 12,582,912 scalars, or 48 MiB. Three formats require 144 MiB and four require 192 MiB. With two gradient variants these become 288 and 384 MiB. A full 128-component FP32 gated-vector table takes 6 GiB per format. Streaming by layer or block can reduce resident memory. These figures exclude the reference trace, queue state, workspace and projection outputs.

  Compute g^loc by retaining all same-token paths and removing backward contributions through forward edges that advance token index. In a causal graph a path advancing beyond t cannot return to loss_t. Thus under A4 the same-token backward computes exactly the diagonal token derivative. Compute g^full by the uncut summed-loss backward. E-0153-p3 §4 reports 89–93 seconds and 29.3 GiB for a 16.5K FP32-state HF backward in E-0138. This is a feasibility prior for the uncut arm only.

  The break-even condition at the intended P is
    t_reference+t_gradients+t_capture+t_sweeps+t_assembly(P)
      < t_direct_clamped(P)
  for equal outputs and precision. If a live comparison is intended, report t_direct_live(P) and its forecast error separately. A count of format sweeps proves reuse of state work. It does not prove wall-clock savings against a different, live computation.

  Step 7. Error, rival separation and the ordering certificate.

  First work entirely in the clamped trace norm. Let s_P be the direct clamped signed trace, ŝ_P the assembled trace and ‖s_P−ŝ_P‖_T≤ε_P. Exact vector reconstruction with matching arithmetic has ε_P=0. A validated numerical allowance can cover projection and implementation differences.

  The triangle and reverse triangle inequalities give
    max(0,√Ĉ_P−ε_P)≤√C_w^c(P)≤√Ĉ_P+ε_P,     Ĉ_P=‖ŝ_P‖_T².          (8)
  Subtracting the upper bound for B from the lower bound for A proves the strict root-margin condition in the statement. For a direct cost-gap interval use
    L_P=max(0,√Ĉ_P−ε_P)²,    U_P=(√Ĉ_P+ε_P)²,
    C_w^c(A)−C_w^c(B) ∈ [L_A−U_B,U_A−L_B].                       (9)
  Expansion and Cauchy–Schwarz also give the earlier cak1 step 8 magnitude bound
    |C_w^c(P)−Ĉ_P|≤2√Ĉ_P ε_P+ε_P².
  This symmetric magnitude bound can be looser for deciding a sign.

  For the clean rival let s^0_P be its trace and d_P=ŝ_P−s^0_P. On the shared computation,
    Ĉ_P−C^0_P=2⟨s^0_P,d_P⟩_T+‖d_P‖_T².                            (10)
  Thus the signed forecast difference for a pair is exactly the difference of the right sides of (10). If only u_P=‖d_P‖_T and v_P=‖s^0_P‖_T are retained, it lies in
    [u_A²−2v_Au_A−u_B²−2v_Bu_B,
     u_A²+2v_Au_A−u_B²+2v_Bu_B].                                 (11)
  This follows by applying Cauchy–Schwarz independently to the two products. It is a conditional range on observable constants. It admits cancellation even when incoming-error dependence is large.

  For an a priori finite ceiling, write F_h(r,z)=D_{h,t}r/s plus any fixed offset for a gated RMS map with linear gate and normalization weights collected in D. Since ‖r/s‖≤√d_v, fixed offsets cancel and
    |a^loc_{h,t}|≤2√d_v ‖D_{h,t}ᵀP_hᵀg^loc_{ℓ,t}‖₂.
  Sum these bounds within each layer, add any validated arithmetic allowance at that read and take the squared trace norm to obtain B_max on the reference trace. Both the actual clamped and clean finite-readout costs lie in [0,B_max] under that readout convention. Their individual paired gaps lie in [−B_max,B_max], and the difference of gaps in [−2B_max,2B_max]. Use the appropriate operator bound if the gate and normalization order differs. This ceiling explains why an exploding raw state alone does not give a lower bound on the projected gap. Equation (10) is much more informative once the traces exist.

  For live replay, let A_t^L,B_t^L be the plan's actual input-dependent transition and write. Subtraction of the reference recurrence yields
    E_t^L=A_t^L E_{t−1}^L+(A_t^L−A_t)S_{t−1}+(B_t^L−B_t)+η_t^L,
  with η_t^L containing its own codec, PW and arithmetic injections. The query and output gate can also change. These changes begin to depend on other heads' choices through downstream activations. They are distinct from the omitted between-layer products in (2).

  If the live trace is measured, its difference from the clamped trace can be inserted in (8) as a retrospective diagnostic. A bound obtained this way for P already requires evaluating P. There is no assumption here transferring that bound to an unseen plan. Consequently equations (8)–(11) certify clamped ordering and forecast separation only. A live measurement can separately establish an observed generic-stream ordering before accuracy generation.

  Step 8. Precision and decision.

  For frozen paired clamped predictions D̂ and D_0, let d=D̂−D_0. Let a be the combined deterministic cost-gap allowance and σ the standard deviation of the relevant paired error across independent generic units. Under A3 a normal-approximation planning half-width is a+1.96σ/√n. A sufficient planning target for distinguishing the forecasts is
    n > [1.96σ/(|d|/2−a)]²,   provided |d|>2a.                     (12)
  This is an approximate precision calculation conditional on the pilot variance and independent units. Use a paired cluster interval or an appropriate small-sample interval for the actual decision. If the denominator is nonpositive, increasing document count alone does not meet this precision target. Improve arithmetic correspondence or retain an unresolved comparison.

  For ranking, use the locked p3 score orientation so that larger preference for A corresponds to larger paired accuracy A−B. For a cost use C(B)−C(A). Compute the Spearman statistic on all locked pairs and sign accuracy on the predeclared decisive subset. Resample plans and preserve their induced paired comparisons. The 211 edges do not provide 211 independent plans.

  The p3 simulation gives an empirical scale for the required gain. Under an additional planning approximation that the detectable difference scales as the inverse square root of the number of independent plans,
    n_plan(g)≈22(0.26/g)².                                        (13)
  This gives approximately 66 plans for g=0.15, 88 for g=0.13 and 149 for g=0.10, rounding upward. These are extrapolations from the reported simulation, with comparable plan diversity, item noise and graph structure assumed. They require a new power simulation before an expanded verdict experiment.

consequences:
  - >-
    For the state decision, use the shared table as a candidate reranker of complete fixed-K3 plans. The within-layer products usually prevent converting it directly into independent additive DP prices. Keep the incumbent allocation rule pending the forecast and verdict checks.
  - >-
    Equation (7) gives a pre-accuracy test of whether accumulated products reverse a diagonal ordering on a particular clamped trace. The gradient substitution and same-reference Eq. 8 decomposition in step 4 distinguish this explanation from a reversal caused by omitted future-token sensitivity.
  - >-
    At approximately 7 MB, E-0153-p1 reports that 11 of 12 primary builder-excluded Eq. 8 misses lie in this family, with most sums around 5.1–6.4 and accuracies spanning 28–56%. The measured range motivates testing close contrasts. It supplies no sign or size for the missing projected products. The locked p3 analysis is the relevant ranking experiment.
  - >-
    D82 and DG82 have 9,084,000 and 9,078,880 state bytes, corresponding to approximately 5.7755 and 5.7722 effective bits/value under the archive accounting. Their difference is 5,120 bytes, approximately 0.056% of D82. E-0153-p2 §6 gives G(D82)−G(DG82)=−0.0507. Its p39 comparison gives DG82−D82 accuracy +5.21±1.77 percentage points. The separate p3 locked comparison gives +3.17±1.05 points. Keep the two estimators separate. Neither observation determines the sign of the generic C_w gap.
  - >-
    A resolved clamped reversal establishes the conditional mathematical case behind (a) for the tested pair. Additional live and held-out verdict evidence is required for allocation. A common proportionality claim in (b) needs the stronger matched conditions of step 4. Failure to resolve a moderate archive gain establishes neither proportionality nor absence of useful information.

does_not_imply:
  - "The clamped table predicts the live order of an unseen mixed plan within a known error."
  - "A change in the Eq. 8 ordering is caused by temporal or head products merely because the new cost contains them."
  - "The token-local projected square is an identity for loss change, future-token influence, free-running accuracy, stopping or repetition."
  - "The magnitude of a state-growth ratio determines the sign or magnitude of a gated sensitivity-weighted readout difference."
  - "A generic state comparison at fixed K3 determines the best joint KV and state allocation at another budget or horizon."
  - "A non-significant archive gain justifies dropping the target as equivalent to Eq. 8."

predictions:
  - quantity: "Direct clamped mixed-plan cost gap minus the exact reassembled gap on held-out plans and streams"
    value: "0 in matching separable arithmetic. With finite allowances, the direct gap lies in [L_A−U_B,U_A−L_B] from (9)."
    from: "derived (steps 3, 6 and 7). No fitted constants."
    uncertainty: "Zero for the exact algebra. Kernel and projection allowances must be established on the intended path."
    refuted_if: "A held-out mixed-width replay falls outside the frozen allowance with identical reference inputs, phases and gradients. This rejects the asserted implementation correspondence."
  - quantity: "PW timing for a new branch with m=8 and uninterrupted decode"
    value: "Eight propagated queue reads after birth, merge after read i+8, first possible old-codec effect from that merge at i+9."
    from: "derived (step 1 and GGA Algorithm 1)."
    uncertainty: "Zero under the stated queue schedule."
    refuted_if: "The executed branch is consumed or merged at another phase. The path then requires its actual event schedule."
  - quantity: "State replay and scalar table resources for 22 plans"
    value: "With exactly three eligible formats, 3 versus 22 dense local sweeps, a 7.33-fold reduction in head trajectories and 144 MiB per FP32 scalar-gradient table. With four formats, 4 versus 22, a 5.5-fold reduction and 192 MiB."
    from: "derived (step 6), using 768 heads, T=16,384 and the 22-plan p3 lock."
    uncertainty: "Conditional on the requested format set. Storage excludes captured activations and workspace. The reduction is not a wall-clock prediction."
    refuted_if: "The format set is as stated but clamped head trajectories require additional plan-dependent states, or the scalar count differs under the stated representation."
  - quantity: "Independent arithmetic consistency check on the E-0148-p1 controlled codec fixture"
    value: "The reported squared-norm ratio 1.42045 predicts a norm ratio √1.42045≈1.19183."
    from: "derived (Euclidean norm identity), using the fixture's energy ratio and withholding its reported norm ratio 1.1918 from the calculation."
    uncertainty: "Agreement to the reported rounding."
    refuted_if: "The two ratios disagree beyond reporting precision for the same fixture. This checks units only and provides no independent evidence for a C_w forecast."
  - quantity: "Controlled two-write contraction fixture"
    value: "With unit matched sensitivities at one read, surviving contributions (+1,+1) versus (+2,−2) give diagonal energies 2 and 8, signed energies 4 and 0, and C_w(A)−C_w(B)=4/16,384=0.000244140625."
    from: "derived (steps 3–4), using the coherence construction already covered by cak1."
    uncertainty: "Zero in the specified fixture. These are chosen contributions, with no claim that the deployed codec produces them."
    refuted_if: "The implementation fails to reproduce the specified contractions or ordering."
  - quantity: "Controlled future-token sensitivity fixture"
    value: "For a unit write coordinate, one affected read, zero local derivative and unit future derivative, C_lin^loc=0, C_lin^full=1/T and Eq. 8=1/(2N_h)."
    from: "derived (step 4, equations 3–6)."
    uncertainty: "Zero under the stated derivatives."
    refuted_if: "The respective backward and scoring implementations do not reproduce these values."
  - quantity: "Clamped paired cost difference relative to clean-snapshot propagation, including the final 128-token blocks"
    value: "D̂−D_0 equals the difference of the two expressions in (10), bounded by (11). Before capture the trace-dependent range includes zero and both signs. The conservative common ceiling is [−2B_max,2B_max]."
    from: "derived (step 7). B_max, u_A, u_B, v_A and v_B are named measurable constants. No real-plan C_w constants were fitted."
    uncertainty: "Use the matched arithmetic allowance and document uncertainty in (12). The late-block improvement forecast is a judgment from facts/codex_discussion_5.md."
    refuted_if: "The recorded clamped contrast violates the frozen numerical bound. A resolved absence of incremental predictive accuracy against a separately executed clamped replay rejects the proposed practical benefit of the extra mechanism."
  - quantity: "Live C_w(D82)−C_w(DG82) and the incumbent score difference"
    value: "Incumbent Eq. 8 2K −0.0507. The proposed live C_w sign is positive as a judgment. No defensible real-plan numerical magnitude is identified."
    from: "derived subtraction of facts/E-0153-p2.md §6 for the incumbent. Judgment from facts/codex_discussion_5.md for the proposed sign."
    uncertainty: "Unknown live document variance and qualified same-plan spread. The p3 accuracy uncertainty is in different units."
    refuted_if: "A resolved negative live C_w gap rejects the proposed sign. A gap overlapping the qualified null remains unresolved."
  - quantity: "Held-out archived 7 MB ranking"
    value: "Judgment predicts a gain above zero over the strongest frozen rival. Existing 2K Eq. 8 Spearman is 0.639 and the long-memory rule is 0.380. A gain near 0.26 corresponds to about 0.899 against the recorded incumbent."
    from: "Judgment for improvement, measured baselines from facts/E-0153-p3.md §2, derived arithmetic for the resolution scale from §3."
    uncertainty: "The gain of 0.26 is an archive power estimate, not a prediction of the new score. No model-derived positive lower bound is available."
    refuted_if: "A resolved nonpositive gain rejects superiority on the evaluated population. A nonpositive observed gain fails the locked descriptive ranking prediction. A positive estimate with an interval spanning zero remains unresolved."

rival:
  model: >-
    The strongest same-target mechanistic rival is PW-aligned clean-snapshot propagation with the same historical reference convention, nonlinear gated readout, signed time and head products and token-local gradient. For allocation retain Eq. 8 at 2K and 16K, the p3 long-memory width rule and the unweighted control. Also report the full-gradient diagnostic and event-diagonal ablations. If an affine calibration of an incumbent to C_w is attempted, fit its intercept and slope only on independent generic pilot plans and freeze them before the comparison.
  predictions: >-
    The clean rival predicts D_0=‖s^0_A‖_T²−‖s^0_B‖_T², with the same nonlinear readout. Its predicted discrepancy from the assembled calculation is the negative of the paired difference in (10). It agrees exactly when the changed injections have no net effect on that squared contrast. Both the 2K Eq. 8 and long-memory rules prefer D82 to DG82 in E-0153-p3 §2. The locked 7 MB decisive signs are 129/158 and 104/158 respectively. The 16K Eq. 8 prediction and real-plan clean gaps are unmeasured. Freeze them before the held-out comparison. The supplied facts contain no target-unit observations on which to fit an affine C_w rival or validate a nontrivial out-of-sample C_w number.
  diverges_at: >-
    Against clean accumulation, divergence is the signed interaction and squared discrepancy in (10). Against the event diagonal, the exact divergence is ΔW+ΔH in (7). Against matched Eq. 8, future sensitivity, cross-read contraction, coordinate products and source differences must be separated using step 4. A comparison of expensive real-write replay against one-step residual norms would miss the strongest available rival.

design:
  choice: >-
    Construct the clamped signed head-format table for whole-plan reranking and mechanism diagnosis. Use exact local PW trajectories and finite nonlinear gated vectors, with scalar contractions when their arithmetic is validated. No sparse probe. No change to the deployed allocation rule is justified yet.
  differs_from_incumbent: >-
    Eq. 8 supplies additive prices from candidate snapshots and full-loss writeback weights. The proposed calculation retains the read axis, repeated injections and signed within-layer interactions at each individual head's chosen width. It reuses the trajectories across plans. The clean signed rival retains these interactions while removing the carry-dependent injection change.
  deciding_test: |
    1. Preserve the p3 lock, its K3 eligibility, pair orientation and builder labels. Freeze generic calibration documents, separate evaluation documents, supported formats, arithmetic conventions, block aggregation and timing accounting. Use the same codec and actual persistent bytes. Use only permitted calibration strides and the required 128-token cache protocol.

    2. Smoke one generic stream. Check A1–A2 using two mixed-width layers around the four event phases. Compare the local backward against individual token losses. Run the uncut backward on the same reference. Capture the gated projected output explicitly, since E-0153-p3 §4 found only pre-normalization capture in the existing instrumentation.

    3. On the pilot pair and a reserved additional plan, build the format table and clean rival. Freeze D̂, D_0, their 128-token curves and the two-gradient diagnostics before direct mixed-plan replay. Check (8)–(12), including 2-bit growth heads separately. Time the shared calculation and direct clamped replay at the intended archive size. A replay identity check alone verifies the implementation of known propagation. The informative comparison is the size and predictability of the clean residual discrepancy at equal inputs and the amortized cost of computing it.

    4. Run matched live teacher-forced arms and exact same-plan repeats on independent generic documents. Separately qualify the rounding perturbation as a redraw control. Evaluate the held-out clamped and clean predictions against the same measured live gap, using signed error, absolute paired error, sign and calibration. A resolved reversal rejects clamped transfer for that contrast. A null that fails qualification leaves the related live decision unresolved. This is an empirical transfer check and supplies no universal ε for other plans.

    5. Score every locked archive plan using the frozen calculations. Compare C_w, C, clean propagation, the two Eq. 8 horizons and the long-memory rule on the same 211 pairs. Show the gradient and source ablations. Use the p3 plan bootstrap, the 158 decisive-pair signs, leave-one-plan-out sensitivity and the secondary builder-exclusion subset. When choosing the strongest of several rivals, recompute the strongest rival within each resample or use simultaneous paired bounds. Do not import the single-incumbent 0.26 resolution as a guarantee for this stronger comparison.

    6. Confirm archive superiority only when the prespecified paired lower confidence bound exceeds zero against the strongest rival. Reject the superiority claim when a properly powered comparison places its upper bound at or below zero. A point estimate at or below the incumbent also fails the descriptive locked prediction. Otherwise report unresolved. In particular a moderate positive gain with an interval crossing zero does not justify declaring equivalence or dropping C_w. The p3 simulation suggests roughly 88 independent plans for a gain of 0.13 under (13). Recheck that estimate with the intended new plan and item structure.

    7. Retain the added write mechanism as a practical forecast only if it improves held-out prediction against the clean rival at comparable resources. A resolved lack of useful improvement supports the simpler rival. If the shared calculation fails to amortize or live transfer fails, retain live C_w only as a measured reranking diagnostic. A favorable forecast and archived comparison warrant the prospective equal-memory accuracy verdict on fresh items. Keep Eq. 8 as incumbent until that decision is supported.

obligations:
  - what: "A1 and A2, including kernel correspondence, projection arithmetic and distinct format count R"
    check: "Compare format sweeps against directly clamped mixed-width updates and projection outputs at prefill, first read, first eviction and a chunk boundary. Record the actual dispatch and quantizer formats."
    outcomes: "Agreement permits the table theorem on that path. A coupled operation requires explicit reassembly or a narrower format-dependent table. A failed correspondence invalidates the claimed numerical implementation."
  - what: "A4, g^loc, g^full and the sensitivity of ordering to future-token paths"
    check: "Verify token-local gradients on a short slice and run an uncut backward on the shared generic reference. Rescore the same δ with both gradients."
    outcomes: "Stable orders support robustness to this substitution on those traces. Reversals require reporting the gradient choice as an explanation and prevent attributing the entire disagreement to Eq. 8's missing source products."
  - what: "Temporal, coordinate and head products in equation (7)"
    check: "Compute head diagonals directly from the table. For pilot contrasts retain the write-source expansion or propagate separately labelled source partitions, checking their sum against the exact signed trace. Compute the matched snapshot contractions in step 4."
    outcomes: "A resolved controlled reversal establishes the relevant interaction on that contrast. Small or cancelling products leave other explanations open. A source partition measures only products between its partitions unless the full within-partition terms are recovered."
  - what: "Carry-dependent residuals at 2, 3 and 4 bits, and constants u_P, v_P and B_max"
    check: "Evaluate the existing csx1 matched-carry diagnostic on selected merge inputs and compute the integrated clean and actual clamped traces on the same generic documents. Record the observed scale, code and arithmetic changes."
    outcomes: "The observed projected discrepancy determines (10)–(11). A large raw finite difference with a small projected effect supplies little reason to keep the mechanism. E-0148's solo growth result cannot substitute for the 4-bit or mixed-plan observation."
  - what: "Clamped arithmetic allowances ε_P, timing and memory"
    check: "Validate scalar assembly against vector reassembly and direct clamped mixed-plan replay. Time reference capture, backwards, format sweeps, clean sweeps and all reductions separately."
    outcomes: "Use exact vector reconstruction when scalar arithmetic cannot meet (8). A failed break-even comparison removes the cheap-forecast claim at that archive size."
  - what: "A3, same-plan null, document variance σ and live transfer"
    check: "Use paired independent generic documents, exact repeats and qualified same-plan perturbations. Compare live and clamped signed traces first on pilot plans and then on excluded plans without refitting."
    outcomes: "A resolved live reversal rejects transfer on its scope. Stable observed agreement supports a limited empirical forecast. Unqualified redraw or inadequate precision leaves the live conclusion unresolved. A general forecast bound would require a separately justified uniformity or distributional assumption."
  - what: "Matched Eq. 8 16K table, rival calibration and archive resolution"
    check: "Freeze the 16K calibration, clean competitor and any generic-only fitted rival before evaluation. Apply the p3 comparison and simulate additional plan counts if the expected effect is moderate."
    outcomes: "A resolved gain supports the next equal-resource verdict. A resolved loss favors the incumbent. Insufficient resolution remains unresolved. No benchmark result supplies missing C_w calibration constants."
```