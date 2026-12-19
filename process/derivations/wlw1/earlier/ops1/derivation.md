```derivation
status: "derive"
framing: >-
  refined: At fixed W4 and K3, which part of the finite price of a state-width
  change comes from a changed state residual, a changed downstream response,
  or the comparison with a teacher that already differs from the operating
  point? The attenuation reported by p73 is real for its signed distance
  increment. Its cause and transfer to an equal-byte exchange remain open.
  The two candidate answers can both hold. A live operating-point response
  can differ from Eq. 8 at K3 while its cheap, diagonal approximation is
  Eq. 8 at K3. The decision is whether a distinct cheap term can predict a
  held-out exchange with enough precision to justify scoring the 21 plans.

feasibility:
  nearest: >-
    GGA+PW Eq. 8 already combines candidate state residuals with squared
    writeback adjoints. Its PW calibration uses historical-state snapshots
    and keeps the recent-write queue. STEPQuant already derives temporal
    propagation of write errors. CAK-1 proof steps 1–6 give the signed
    loss expansion and its diagonal and Fisher limits. The closest theory
    for the K3 mechanism is fixed-grid quantization with phase-dependent
    error. For conditioning versus marginalizing an existing noise state,
    the closest results are the relative-entropy chain rule and Louis's
    missing-information identity. Scale–State Feedback already shows that
    varying the fitted grid can change recurrent trajectories and uses
    scale yoking to test that mechanism.
    [GGA+PW, §§4.2–4.3 and Appendix B.4](https://arxiv.org/html/2610.39931v1),
    [STEPQuant](https://arxiv.org/abs/2609.38169),
    [Gray and Neuhoff, Quantization](https://pzs.dstu.dp.ua/ComputerGraphics/ic/bibl/Gray_and_Neuhoff__1998.pdf),
    [Louis, 1982](https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1982.tb01203.x),
    [Scale–State Feedback](https://arxiv.org/abs/2610.15139).
  adds: >-
    Extend k3b1 step 8, which rules out transferring p73's band ratios to a
    particular Eq. 8 exchange. Separate the signed p73 increment from the
    positive divergence of the state intervention at the K3 operating point.
    Then derive a directional K3 boundary statistic that distinguishes
    suppression of individual responses from suppression of their mean
    squared size. Repeatedly losing sub-cell perturbations can coexist with
    a larger mean squared response. This yields a numerical mechanism check
    using one captured trace, followed by an intact equal-byte contrast
    only if the local mechanism can affect a plan margin.
  forecast_vs_rival: >-
    For an unclipped fixed-grid K3 coordinate with uniform phase and matched
    linear downstream gain, displacements of one quarter and one half of
    a cell give normalized squared responses of 4 and 2, respectively.
    The affine transport rival, matched on the same decoded displacement
    and readout, gives 1 and 1. At one full cell both give 1. Arbitrary
    observed phase gives a ratio from 0 to 16 at one quarter cell and from
    0 to 4 at one half cell. These are conditional ranges for the isolated
    route. The paper's square-gradient cost at K3 is the allocation rival.
    It gives a quadratic scaling under rescaling the same residual with
    fixed adjoints, and it requires a real matched capture for a plan
    forecast. There is no defensible numeric plan-gap separation from it
    in this packet.
  inputs:
    - what: "p73 teacher-relative increments, harness, and band ratios"
      source: "facts/E-0128-p73.md, Answer 2 and Setup"
    - what: "Directional pre-K3 displacement, boundary phase, group membership, realized scales and offsets, and readout gain"
      source: "check: capture matured K3 groups on one permitted strided reference trace and one single-head perturbation. Use the actual pack/decode rule and replay the captured coordinates with frozen and refitted metadata. Trace the unchanged-KV bypass separately."
    - what: "Candidate state residuals, K3 Eq. 8 adjoints, and signed adjoint contractions"
      source: "check: one strided W4/K3 forward capture and one backward on common non-benchmark continuation tokens, with head-local codec simulation over the legal widths at sampled historical writes"
    - what: "Paired finite response, background drift, and packed plan bytes"
      source: "check: matched live forward calls for one predeclared exchange and a same-plan control. Read the packed byte ledger and verify width-3 support and per-plan scale-weight keys before using any archived plan."
  held_out: >-
    For the mechanism, reserve whole non-benchmark traces and matured groups,
    with one early and one late individual head chosen before looking at
    responses. Use 4-bit state edits and held-out amplitudes on the isolated
    branch, then check one legal equal-byte exchange on fresh common traces.
    The p73 3-bit cells serve as a retrospective check on a 2-bit-calibrated
    phase model. The 21 plans serve as an archive screen after forecasts
    are frozen. Benchmark outcomes remain verdicts.
  precision_needed: >-
    To compare two frozen scalar forecasts in absolute error, the paired
    response interval must resolve their midpoint. It must also resolve
    zero to judge exchange order. For the quarter-cell and half-cell
    forecasts the midpoints are 2.5 and 1.5 in normalized energy units.
    Include uncertainty from gain, phase and arithmetic. Sample by
    independent trace, with plan-level uncertainty for archive ranks.
    p76 reports 4–8% trace SE on selected single-head costs. That precision
    is a starting point for the controlled contrast. E-0154 p1's closer
    C_w contrast changes sign under rounding-size perturbations, so its
    plan precision cannot be inferred from those single-head SEs.
  blocked_by: >-
    The diagnostic is feasible. An allocation design is blocked by the
    missing bound on the held-out joint response and by the absence of a
    frozen numerical disagreement with Eq. 8 at K3. The cheapest first
    check is the directional boundary statistic and same-trace transport
    control, alongside the K3 adjoint baseline. A resolved local effect
    earns a single predeclared exchange only if its predicted correction
    clears the baseline margin and precision allowance. A small effect,
    unstable background, or unresolved margin keeps Eq. 8 as incumbent.

model: |
  Index scored positions by t on a fixed continuation. For each position,
  p is the common teacher's probability vector, q is the probability vector
  of a legal background state plan with K3 on, and s is the probability
  vector after the state edit. Suppress t on these vectors. Apply the same
  averaging mask in all three arms. Let F(P) denote a declared scalar
  teacher-forced cost for plan P on that mask. Write H for a single head
  and write b→b' for an edit of its state width. The background specifies
  every other head's width and the incoming state and KV history. A
  recurring width edit runs its own PW-S8 history from the common prefix.

  For the local K3 check, x is a realized scalar pre-quantization K or V
  coordinate in a matured group, d is its signed displacement caused by
  an individual state edit, and Δ is its grid spacing. Q_m is its decoded
  quantizer with metadata m. The isolated route uses the same scalar
  downstream gain γ for the quantized displacement and the continuous
  displacement. In a live block, direct query and residual-stream routes,
  unquantized recent KV, multiple crossing coordinates, and subsequent
  refits coexist with this route.

assumptions:
  - id: A1
    statement: "The arms use identical W4 weights, forced tokens, scored positions, arithmetic convention and eligible cache schedule. All scored output laws have positive entries."
    basis: "A paired strided run supports this comparison. A shared vocabulary coarsening is also valid when applied identically in every arm."
    check: "Compare trace and mask hashes, dispatch, and same-plan forward parity. A mismatch changes the estimand."
  - id: A2
    statement: "For the scalar route calculation, the group is mature, the metadata are frozen, the decoder uses a uniform grid with spacing Δ, both endpoints avoid ties and clipping, and the compared quantized and continuous displacements have the same nonzero linear gain γ."
    basis: "A captured mature coordinate can be replayed with frozen metadata and one isolated readout."
    check: "Log codes, metadata and clipping. Check readout linearity with signed injected decoded displacements. Outside this regime use the observed finite decoded difference and record the bypass response."
  - id: A3
    statement: "For the uniform-phase forecast, the starting phase within its cell is uniform conditional on signed d, Δ, and γ. The optional p73 calibration instead assumes a constant relative directional boundary density over the tested displacement interval and a common effective displacement per band and width."
    basis: "Uniform phase gives a quantization null. The packet provides no phase measurements for the deterministic K3 codec. The constant-density calibration is a deliberately simple rival for the reported attenuation."
    check: "Estimate gain-weighted directional boundary frequencies by amplitude on reserved traces. Phase clustering or changing effective gains limits the forecast to a measured conditional frequency."
  - id: A4
    statement: "A cheap exchange forecast uses a linearized signed readout or a squared-gradient approximation only when its total paired error, including changed codec residuals, sensitivity drift, branch crossings and interaction of the two head edits, is bounded by ε for the declared observable."
    basis: "This is testable on a specific contrast. The recorded sub-additivity and stride and arithmetic differences give no global bound."
    check: "Freeze the proxy before the matched live contrast and measure its error and same-plan spread. A bound exceeding the exchange margin leaves the sign unresolved."

statement: |
  Under A1 the exact teacher-relative width increment is F(P')−F(P).
  For JSD this signed increment equals a signed interaction with the
  existing teacher discrepancy plus a nonnegative curvature term along
  the finite probability chord. The paired KL at the operating point
  supplies a different, nonnegative response diagnostic.

  Under A2, for 0 < |d| ≤ Δ the isolated route's mean squared response
  divided by the continuous route's mean squared response is
  Pr(crossing)·Δ²/d² for fixed d, Δ and γ. Under uniform phase in A3 it is
  Δ/|d|. Attenuation in this comparison requires a directional crossing
  probability below (|d|/Δ)². Under A4 an equal-byte order is determined
  once the paired proxy error interval lies strictly on one side of zero.

proof: |
  1. Define the signed price before choosing a reduction. For a single
     reference background P, the width increment at head H is
     F(P with H=b')−F(P with H=b). For p73 take F to be mean JSD from p.
     Fix t and let v=s−q. Put f_p(u)=JSD(p,u), with natural logs.
     Differentiating the defining sum of the two KLs to (p+u)/2 gives
     ∂_i f_p(u)=½ log(2u_i/(p_i+u_i)) and
     ∂²_ii f_p(u)=½ p_i/[u_i(p_i+u_i)], with mixed derivatives zero.
     By A1 the entire chord q+λv lies in the positive simplex.
     Integrating the derivative twice gives the exact finite identity

       f_p(s)−f_p(q)
         = ½ Σ_i v_i log(2q_i/(p_i+q_i))
           + ½ ∫₀¹ (1−λ) Σ_i p_i v_i² /
                      [(q_i+λv_i)(p_i+q_i+λv_i)] dλ.       (1)

     Hence a small increment can arise from a small v, small weighted
     curvature, or cancellation by the signed first term. That term can
     also amplify the increment. At q=p it vanishes. At finite
     perturbations, even an unchanged v can give a changed increment.
     Larger q_i at fixed p_i lowers that coordinate's curvature, while
     lowering q_i raises it. Also 0 ≤ JSD ≤ log 2 because each mixture
     density dominates half of either argument. Neither the global cap
     nor a small observed mean JSD establishes local saturation.
     Equation (1) can be evaluated on paired logits already captured,
     using direct subtraction for the curvature remainder. It is a
     diagnostic identity for p73, with no new JSD objective.

  2. The operating-point divergence is D_KL(q||s). For finite logit
     displacement z with s=softmax(log q+z), it equals
     log Σ_i q_i exp(z_i)−Σ_i q_i z_i by substitution. Its exact
     integral is ∫₀¹(1−λ) Var_{softmax(log q+λz)}(z) dλ, obtained
     by differentiating log Σ_i q_i exp(λz_i) twice. Locally this is
     ½ Var_q(z), where the neglected terms depend on the actual
     finite logit displacement. The diagnostic is zero exactly when
     s=q. Applied with and without K3, it compares finite responses
     using each operating point's output metric. A shared logit
     readout or a fixed projection is needed to compare transmission
     with terminal curvature held fixed.

     A different masking law applies when the observed output is a
     mixture over a hidden noise state U with the same input law in
     both arms. Factor the joint laws first as P(U)P(Y|U) and then
     as P(Y)P(U|Y) in the KL sum. The difference between mean
     conditional KL and marginal output KL is the mean posterior KL,
     which is nonnegative. It is zero when the two posteriors agree
     almost surely. Under a common stochastic garbling of both arms
     the same identity with Y as garbled output proves contraction.
     For example, a scalar Gaussian shift d at fixed observation
     variance σ² has KL d²/(2σ²). Adding common independent Gaussian
     noise of variance τ² multiplies it by σ²/(σ²+τ²). If the noise
     instead changes the shift or the channels between the arms,
     there is no such order. Native K3 has yet to be shown to be a
     common garbling of KV-off outputs. Friis's cascade rule assumes
     the corresponding linear gain and noise-power model, and the
     psychophysical increment threshold requires a calibrated
     observer and response distribution. The packet identifies
     neither for these plans.
     [Friis, Noise Figures of Radio Receivers](https://www.worldradiohistory.com/Archive-IRE/40s/IRE-1944-07.pdf#page=79),
     [Legge and Foley, Contrast Masking in Human Vision](https://opg.optica.org/josa/abstract.cfm?uri=josa-70-12-1458).

  3. Fix a K3 grid as in A2 and let a=|d|/Δ. For a≤1, the decoded
     difference is zero if the directional distance to the next
     boundary exceeds |d|. Otherwise it is sign(d)Δ. Thus the
     normalized energy is π(a)/a², where π is the crossing
     probability on the declared conditional sample. If a varies,
     the aggregate ratio is Σ γ²Δ² 1{crossing} divided by Σ γ²d²,
     with the same observation weights. Under the uniform phase in
     A3, the boundary strip occupies fraction a of each cell. Then
     π(a)=a and the energy ratio is 1/a. A majority of inputs can
     lose the perturbation while the crossing inputs dominate the
     squared response. With a general phase law the response is
     hidden, preserved, or amplified in mean square as π(a) is
     below, equal to, or above a².

     For a=n+f, with integer n≥0 and 0≤f<1, the uniform-phase
     decoded displacement in cell units is n or n+1 in magnitude
     with probabilities 1−f and f. Its second moment is a²+f(1−f).
     The normalized ratio is 1+f(1−f)/a² and approaches 1 at large
     displacements. A grid-aligned or phase-depleted background
     instead has a dead zone until the relevant boundary is hit,
     followed by a finite step. This gives contrasting predictions
     at smaller 4-bit edits and larger controlled edits. The
     comparison uses measured displacement at the K3 coordinate.
     State width alone does not fix that displacement.

  4. To localize the effect, capture a reference layer input and
     the input after a single-head state edit. With m₀ and m₁ the
     resulting K3 metadata, the exact decoded difference is

       Q_{m₁}(x+d)−Q_{m₀}(x)
         = [Q_{m₀}(x+d)−Q_{m₀}(x)]
           + [Q_{m₁}(x+d)−Q_{m₀}(x+d)].                    (2)

     The second bracket can change even when the first is zero.
     In the isolated branch compare the frozen-grid arm with a
     continuous displacement arm using decoded value Q_{m₀}(x)+d
     at the same starting point. Compare the refitted arm using
     (2). Then observe the intact edit. A zero frozen-grid response,
     a resolved continuous response and a small refit response
     identify a local dead zone. A substantial refit or bypass
     response limits that attribution. A substantial intact logit
     response with a small teacher-relative increment points back
     to the two terms of (1). Earlier state heads have more
     opportunities for K3 to modify their influence, but their
     effects can also travel through current queries, uncompressed
     cache entries, and the residual stream. A product of per-layer
     attenuation factors would require every route to cross those
     stages and an appropriate conditional moment law. Neither
     follows from depth. The p73 design changed K3 throughout the
     model and cannot distinguish these routes.

  5. State refitting obeys the same accounting. At a PW history
     storage event write U for the true pre-store input and R_b(U)
     for the actual decoded reconstruction with its fitted metadata.
     Define e_b(U)=R_b(U)−U. Then at any matched event

       R_{b'}(U')−R_b(U)=(U'−U)+e_{b'}(U')−e_b(U).          (3)

     This extends drr1's codec-residual accounting to two live
     inputs under K3. K3 can change U and the fitted grid, so the
     residual difference can depend on K3. An additional scale
     penalty would count the same change twice if the price already
     uses that live residual. For causal attribution one can yoke
     the scales at the edited input as in (2). This preserves a
     separate observable intervention. It does not supply the
     residual of an unseen plan. Use the PW read order: old-state
     reconstruction after the current read first affects a later
     read, and the FP8 branches have their own event times.
     See drr1 steps 10–11 and rwe1's Normal decode passage.
     [Scale–State Feedback](https://arxiv.org/abs/2610.15139).

  6. A cheap reference calculation captures historical write inputs
     and K3 adjoints on the same generic text. At the sampled write
     events local codec evaluation gives candidate residuals ê.
     With frozen incoming values the signed first-order term for
     generic next-token NLL is Σ gᵀδê, summing over the edited
     storage events with the common loss normalization. It follows
     by differentiating with respect to additive write injections.
     Smoothness or a matched error check under A4 is needed to
     carry it to finite live changes. Hard rounding thresholds can
     contribute finite jumps missed by this derivative. CAK-1
     already gives the signed expansion. If one adopts centered
     coordinatewise injections, drops correlations and uses the
     squared corpus adjoints as diagonal weights, the resulting
     candidate cost is Σ g_i² ê_i² with GGA's sampling and
     normalization. This is Eq. 8 at K3. Its use of squared
     adjoints supplies a surrogate. It does not follow from
     conditional KL or from (1) without extra assumptions.

     For exchange P→P' let m be the K3 Eq. 8 score difference.
     In the same units write the proposed proxy correction as c.
     If A4 bounds the live paired difference in [m+c−ε,m+c+ε],
     an incumbent preference for P (m>0) survives when
     m+c−ε>0 and reverses when m+c+ε<0. Reverse the inequalities
     for m<0. A useful sufficient condition is |c|+ε<|m|.
     A common positive rescaling of both width gains preserves
     their order. Head- or width-dependent changes near a tie can
     reverse it. The same units requirement is substantive.
     A JSD increment cannot be inserted for c in an Eq. 8 margin.
     k3b1 step 8 already shows that even two valid per-width
     multipliers do not generally transfer to their difference.
     The new boundary statistic tests a cause of the response
     change and supplies no common-unit conversion by itself.

consequences:
  - >-
    Retain Eq. 8 as the allocation incumbent. Compute its K3
    operating-point version as the cheapest distinct baseline capture.
    No supplied constant reorders H7 with HG7 or HX1017 in Eq. 8
    units. E-0154 p2 gives the C_w gaps cost(HG7)−cost(H7)=+0.977
    and cost(HX1017)−cost(H7)=+0.872. In C_w units a paired
    correction would need to exceed those margins in the negative
    direction, including uncertainty. That requirement is a threshold
    for reversing those archive scores. Neither gap anchors Eq. 8
    at K3.
  - >-
    The p73 4-bit early-band increment is negative and unresolved.
    Equation (1) admits this even when the intervention causes a
    nonzero output response. The strongest check of requantization
    is a phase-conditioned readout with a continuous displacement
    at the same K3 background. The strongest check of terminal
    curvature uses the intact logit displacement and the two exact
    terms in (1) on the same examples.
  - >-
    p76 already measures a favorable intact replay order on three
    long traces' plan populations, with H7−HG7 equal to +1.92e−3
    across its 24 traces. It supplies no HX1017 forecast or
    mechanism identification. The recorded 5.1 ± 2.2 point
    reversal near 9 MB shows why a small teacher-forced distance
    cannot establish harmlessness in generation. E-0128 p24b's
    whole-plan/unit-cost ratios of 0.14–0.68 also make independent
    head price transfer a material assumption.
    [E-0128 p76](facts/E-0128-p76.md),
    [fact summary](facts/facts.md).

does_not_imply:
  - "The K3 boundary law for a frozen coordinate determines the sign of a live plan exchange with moving scales, several propagation paths and recursive writes."
  - "The 7 MB distance order generalizes across trace lengths, to the 9 MB match, or to sampled generation."
  - "The observed band split identifies layer 12 as a universal transition or warrants a band multiplier in the allocator."

predictions:
  - quantity: "Frozen-grid crossing probability and normalized squared response on held-out isolated K3 coordinates, at |d|/Δ of 1/4, 1/2 and 1"
    value: "Crossing probability [0.25, 0.50, 1.00]. Energy ratio [4, 2, 1]."
    from: "derived (step 3 under A2 and uniform-phase A3)"
    uncertainty: "Conditional values before sampling. Use paired trace intervals and a gain and arithmetic allowance."
    refuted_if: "With frozen unclipped metadata and validated matched gain, held-out directional crossing frequencies or energy ratios systematically miss these values. A phase miss rejects the uniform-phase premise for that population."
  - quantity: "Frozen-grid normalized energy at a displacement of 1.25 K3 cells"
    value: "1.12 under uniform phase. The displacement occupies [1,2] decoded cells."
    from: "derived (step 3, 1+0.25·0.75/1.25²)"
    uncertainty: "Deterministic conditional formula. Sampling uncertainty enters the phase average."
    refuted_if: "Matched isolated observations with verified uniform phase resolve a different mean after arithmetic allowance."
  - quantity: "3-bit over 2-bit attenuation ratio for the two early p73 bands under a constant directional boundary density and a pure scalar K3 route"
    value: "At least 1 in each band if effective normalized 3-bit displacements are at most the 2-bit displacements. The 2-bit fit then predicts 3-bit attenuation at least 0.24 and 0.30. The 3-bit records give 0.15 and 0.27, ratios 0.625 and 0.90."
    from: "fitted (E-0128 p73 K3-only 2-bit cells) and derived (step 3 with π(a)=κa, giving attenuation κ/a)"
    uncertainty: "Retrospective holdout by width, using p73's aggregate numbers. It assumes a common effective displacement per cell and identifies the local energy with the signed distance increment. Neither assumption is verified. The disagreements are point comparisons and p73 reports coarse band precision."
    refuted_if: "Confirmed paired gaps of these signs together with smaller or equal 3-bit effective amplitudes reject the common-density scalar account of the reported increments. To match the point ratios under that account would require 3-bit amplitudes 1.60 and about 1.11 times their 2-bit amplitudes, respectively."
  - quantity: "Plan-gap sign or Spearman gain of a new cheap per-head model"
    value: "No finite data-supported model separation for a named exchange in the supplied packet."
    from: "derived (steps 1, 4 and 6 identify the missing common-unit paired correction)"
    uncertainty: "The archive's +0.043 C_w rank gain over Eq. 8 2K had paired interval [−0.070,+0.126]. The archive's +0.27 detectable gain and 0.91 confirmation line are decision criteria."
    refuted_if: "A frozen proxy and independently bounded paired error place a named exchange on the opposite side of zero to Eq. 8 at K3, with a resolved held-out observation."

rival:
  model: >-
    Eq. 8 with the same K3 historical snapshots and K3 adjoints is the
    allocation baseline. Affine transport at K3 with gain fixed by the
    matched continuous-displacement arm is the mechanism baseline.
    Intact same-trace replay is the finite-response comparator.
  predictions: >-
    Matched affine transport gives normalized energy 1 at all four
    amplitudes. Eq. 8 scales quadratically when the same residual is
    multiplied by an amplitude with fixed adjoints. Its plan rankings
    require the matched K3 capture. Historically Eq. 8 2K and C_w
    favor H7 over HG7 and HX1017. Long p76 replay favors HG7 over H7
    and has no HX1017 measurement in that comparison.
  diverges_at: >-
    The largest clean diagnostic contrast is at a quarter cell.
    The allocation-level divergence requires a named equal-byte
    contrast with a correction exceeding the K3 Eq. 8 margin and
    paired error. A fitted depth or width multiplier is a rival
    for that contrast.

design:
  choice: >-
    none. The cheap diagonal reduction is GGA+PW Eq. 8 at K3.
    The boundary response is a diagnostic and currently has no
    validated head-to-plan transfer.
  differs_from_incumbent: >-
    The baseline capture conditions the forward states and adjoints
    on live K3. The diagnostic uses signed K3 boundary distances
    and a matched finite displacement rather than a depth multiplier.
  deciding_test: >-
    On fresh non-benchmark text use one W4/K3 reference forward and
    one backward at stride 16 or 32 with the real cache path and
    prescribed dispatch. Capture actual PW events and run the
    legal-width codec calculations locally on sampled historical
    inputs. This avoids a network run per head and width. With
    matched capture and scoring budgets, compare affine transport,
    frozen-grid, refitted-grid and continuous-displacement arms on
    one early and one late head at 4 bits. Then compare the K3
    Eq. 8 forecast and any surviving frozen correction against one
    intact legal equal-byte exchange and a same-plan control. A
    resolved improvement on the exchange earns the frozen 21-plan
    screen against Eq. 8, Eq. 8 at K3 and E-0155 p1 replay. A local
    effect without a resolved exchange leaves the allocator open.

obligations:
  - what: "A1 and plan eligibility"
    check: "Verify K3 maturity, stride and per-token PW dispatch, historical write timing, 3-bit support, scale-weight keys, and actual packed bytes for the nominated exchange."
    outcomes: "Passing gives a common operating point and valid exchange. A mismatch confines the result to its captured harness."
  - what: "A2 and A3, with π(a), γ and the refit and bypass responses"
    check: "Capture the first relevant downstream matured K3 group and its readout on reserved traces. Evaluate the matched scaling arms and the intact edit."
    outcomes: "A depleted boundary strip with weak refit and bypass supports local hiding. Uniform phases support amplification of mean square for sub-cell shifts. A substantial refit or bypass moves the explanation outside the isolated route."
  - what: "Existing teacher discrepancy and output curvature"
    check: "Recover matched teacher, K3-only and edited output distributions if stored. Otherwise collect one strided paired contrast and compute (1) and the operating-point response."
    outcomes: "Resolved cancellation or low curvature identifies a source of the small p73-type increment. A small intact response supports attenuation somewhere in transport and leaves its location to the branch controls."
  - what: "A4, common-unit K3 Eq. 8 margin, and paired error ε"
    check: "Freeze both forecasts and the paired precision target before one equal-byte replay. Compare the simultaneous edit with the local prediction and test rounding-size sensitivity on the same dispatch."
    outcomes: "A resolved opposite sign and smaller held-out forecast error opens the archive screen. A same sign, unstable estimate, or unresolved margin provides no basis for a new allocation score."
```