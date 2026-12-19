```derivation
status: "derive"
framing: >-
  refined: At fixed W4, K3 and PW-S8, when does the error from a head's own
  repeated state rounding have a first-power width marginal, and when does
  that marginal survive in the normalized readout strongly enough to change
  an exact-byte exchange against both Eq. 8 and live C_w? The shallower
  state-direction slope is measured. Its attribution and its transfer to
  readout are open. A first-power component can coexist with scale feedback,
  phase locking and error fed in from the network. The example is feasible
  in the packed byte ledger. Its sensitivities are hypothetical. A resolved
  readout disagreement licenses S2. Direction error alone leaves Eq. 8 as
  the incumbent.

feasibility:
  nearest: |
    Gray and Stockham's [Dithered Quantizers](https://ieeexplore.ieee.org/document/256489/)
    and [Connolly, Higham and Mary](https://doi.org/10.1137/20M1334796) give
    the nearest scalar rounding results. [STEPQuant, Proposition 1 and
    Appendix A.2](https://arxiv.org/html/2609.38169v2) give the propagated
    residual and its cross-injection products. [GGA+PW, §4.2 and Algorithm 1](https://arxiv.org/html/2610.39931v1)
    give the diagonal reference-snapshot price and the buffered decode
    schedule. [Low-Bit Recurrent States in Hybrid Language Models](https://arxiv.org/html/2609.30950v1)
    already gives decay-weighted high-rate allocation under a linear
    noise model. [PACE, §3.2](https://arxiv.org/html/2610.29545v1) models
    cadence under independent injections. [Preserving Updates, §§2.2–2.3](https://arxiv.org/html/2610.15709v1)
    treats lost writes, and [Scale–State Feedback, §§5 and 8](https://arxiv.org/html/2610.15139v1)
    already establishes scale yoking as a mechanism intervention.
  adds: |
    The decision-relevant extension is a test of which rounding quantity
    has the width law. Under exactly the shared uniform phase used for
    the crossing argument, the update-contrast residual has variance
    |d|(Δ−|d|) for |d|≤Δ, yet the full residual has variance Δ²/12.
    The omitted same-token covariance cancels the crossing term exactly.
    The deployed codec can still have a first-power marginal, but it
    needs a separate premise about its actual residuals and their
    propagation. The derivation gives one sufficient premise, its
    measurable constants, and the signed exchange that would make the
    distinction matter. Repeating an oracle yoke to establish that
    scale feedback can occur would repeat the published intervention
    and E-0158.
  forecast_vs_rival: |
    With the same head anchor and Δ halving per bit, first-power predicts
    a log-error drop of 1.386 over 4→6. Squared predicts 2.773. A strong
    empirical control using the archived C_w band slope predicts 0.82
    on that interval, a gap of 0.566 from first-power. The latter is a
    prediction for newly measured C_w only if its archived band slope
    transfers. Native Eq. 8's median drop on this interval is 2.94.
    These are candidate ratios. The archive supplies no effect size
    for free-generation accuracy or live plan harm.
  track_record: |
    ops1 step 3 obtained the uniform-phase crossing identity.
    ops1/review_1.md found that its numerical p73 comparison used a
    signed JSD change in place of squared projected energy. The coarse
    band precision left it unresolved. drr1/review_2.md records a
    1.75-fold miss for the held-out h29 width-6 residual forecast
    9.654×10⁻⁶ and a contrast that tied its fresh rival at margin
    0.579. Its width-transfer assumption was dropped.
    srp1/review_3.md found that the horizon-derived forecast agreed
    with the 2K Eq. 8 choice and that its orthogonality assumption
    removes a potentially coherent term. The replacement here is to
    evaluate the actual signed residual and read projection at each
    legal width using one captured control sequence. A crossing count
    and a fitted decay no longer substitute for either quantity.
    The related live C_w forecasts in facts/plan.md scored 0.681
    versus 0.638 Spearman, with paired difference interval
    [−0.070,+0.126], and 0.715 in replay, with difference interval
    [−0.146,+0.357]. Neither comparison resolved superiority.
  inputs:
    - {what: "Native Eq. 8 width table, 4-bit anchors, live C_w band slopes, existing direction forecasts and exact codec dimensions", source: "facts/width_law.md, facts/plan.md and facts/codec_reference.md"}
    - {what: "Head-local teacher controls a, β, k, q, v, prompt-end state, output gate, normalization inputs and read projection", source: "check: one benchmark-free W4/K3 capture through the 128-token path, with one backward pass if a gradient-weighted read is used"}
    - {what: "Per-width refitted grids, residuals, signed propagated products and queue error under common controls", source: "check: local PW-S8 replay of that capture at the legal widths using the frozen reference arithmetic"}
    - {what: "Effects of live controls and cross-head interactions on one complete exchange", source: "check: paired 128-token-path runs of the two equal-byte arms on reserved continuations"}
  held_out: >-
    The 311 E-0157 head-width cells are held out by plan family and
    reuse the same 24 traces. For a prospective check the sampling
    units are fresh non-benchmark continuation documents, paired across
    widths and arms. Freeze the head-width intervals and one legal
    exchange before scoring. Fresh benchmark items judge locked plans
    only if the allocation gate passes.
  precision_needed: |
    For a single log-drop estimate, a 95% half-width below 0.693
    separates first-power from squared at their midpoint on 4→6.
    Below 0.283 separates first-power from the archived C_w band
    forecast at their midpoint. Cluster by document and check the
    precision on the paired contrast itself. The reported 0.05
    median log SD across plans at a fixed head-width is smaller than
    these targets, but does not estimate uncertainty across new
    documents. Likewise, the historical accuracy resolution of
    roughly 3–4 points in E-0157 supplies no forecast of an accuracy
    gain. For the exchange, require the paired readout interval to
    resolve its sign and the candidate's error relative to both rivals.
  blocked_by: >-
    The conditional derivation is feasible. Promotion to S2 depends on
    a reserved-trace comparison that resolves a feasible exchange
    against both native Eq. 8 and live C_w. The cheapest first check
    is the common-control local replay. A shallow crossing contrast
    with a quadratic total residual closes the crossing-based
    explanation. A shallow total residual with a resolved shallow
    projected marginal merits the paired live exchange. An unresolved
    margin provides no allocation verdict.

model: |
  Work head by head with 128×128 state tiles. Let O_t be the decoded
  compressed old tile. Let S_t be the logical state O_t plus the
  eight queued outer products. Let A_t X = a_t(X−β_t k_t k_tᵀX)
  and B_t = β_t k_t v_tᵀ. The tilde denotes controls realized in
  the compressed run when they differ from the reference.
  Q_{b,s} is the codec at width b and supplied row/column factors s.
  F_b(X) is the Triton factor fit, including the provisional codes,
  column refit, binary16 factors and final code selection. All
  exact tile identities below use real arithmetic with arithmetic
  residuals included in the relevant injection if comparing kernels.

assumptions:
  - id: A1
    statement: >-
      The indexed decode steps follow the frozen PW-S8 reference,
      including queue fill, prompt-end encoding and read-before-write
      timing. Paired comparisons use identical tokens and settings.
    basis: "facts/codec_reference.md, steps 1–8, and the replay-path checks in facts/E-0157-p1.md."
    check: "Check queue retention, code and factor parity, and the read and write time indices before using a trace."
  - id: A2
    statement: >-
      The scalar shared-phase comparison uses an unclipped uniform
      grid and a starting phase uniform modulo Δ conditional on the
      signed displacement d and grid. Both comparator roundings
      use that grid. The single-residual quadratic regime needs
      only a uniform final phase, independently of this comparison.
    basis: "An interior fixed-grid calculation describes either a frozen-factor intervention or an explicitly verified local phase distribution."
    check: "Measure directional boundary frequencies and final residual phases separately, with clipping and ties counted."
  - id: A3
    statement: >-
      One sufficient first-power model for the actual old-tile
      injection is the following scalar or weighted-coordinate
      mixture. With probability p_b = λu/Δ_b ≤ 1, the squared
      residual has conditional mean cΔ_b². On the complementary
      event its conditional second moment is at most Ku². Here
      u>0, λc>0 and K are bounded width-independent constants.
      Classify road-tested events in advance by a fixed normalized
      residual cutoff and verify both conditional moments.
    basis: >-
      Previously stored codes may stay close to the next grid's
      centers during small moves and land farther from them on rare
      events. Whether the actual GGA grid produces the stated
      frequencies is an empirical question.
    check: "Tabulate the actual pre-round residuals and event frequencies on the local replay, separately within each tested width band."
  - id: A4
    statement: >-
      For transferring an injection exponent, the ratio of propagated
      old-rounding energy to injection energy is finite, bounded away
      from zero and approximately width invariant on the tested
      band. For transferring again to a squared readout, the
      corresponding readout-to-state energy ratio has the same
      property. Width dependence of either ratio enters the forecast
      explicitly. Initial error, queue error, fed-in error and their
      signed products must be measured or bounded in the target contrast.
    basis: >-
      Erase and decay are contractive on a common control sequence.
      Projection, phase locking and live control changes can still
      change the ratios.
    check: "Replay each width under common controls, then compare the complete readout with the head-local prediction on reserved documents."

statement: |
  For the frozen PW-S8 codec the accumulated squared error is a
  sum of propagated squared injections and signed products. A
  first-power law for a paired rounding contrast does not imply
  a first-power law for the injected old-tile residual. Under A3
  that injection has second moment λcuΔ to relative error at most
  Ku/(λcΔ). Under a uniform final phase it has second moment
  Δ²/12. Either injection exponent transfers to a state or output
  width marginal subject to the corresponding gain and contamination
  conditions in A4. These are finite-horizon statements. The live
  exchange is a separate prediction.

proof: |
  1. Codec recurrence. By A1, propagate old tile and queue by A_t.
     Re-encode each propagated queue left factor, giving R_{t,j},
     and let W_t = R_{t,0}v_{t-1,0}ᵀ be the single evicted write.
     Empty slots contribute zero. Set X_t=A_tO_{t-1}+W_t,
     s_t=F_b(X_t), O_t=Q_{b,s_t}(X_t) and r_t=O_t−X_t.
     Pop the oldest pair and append the two FP8-encoded factors
     of B_t. The raw read uses (A_tO_{t-1})ᵀq_t, all propagated
     queued pairs and B_tᵀq_t. Thus r_t can first affect the read
     at t+1. Prompt-end fit supplies the initial error.

  2. Add the new queue to O_t. The evicted term now occurs once
     in the tile and zero times in the queue. The logical update
     is S̃_t=Ã_t S̃_{t-1}+B̃_t+r_t+η_t, where η_t is the sum
     of the propagated queue re-encoding differences plus the
     newly encoded outer product minus B̃_t. Subtract the
     full-precision W4/K3 update S*_t=A*_t S*_{t-1}+B*_t.
     Then E_t=Ã_t E_{t-1}+r_t+η_t+f_t with
     f_t=(Ã_t−A*_t)S*_{t-1}+B̃_t−B*_t.
     Here f_t includes changed activations reaching this head,
     including interactions involving the K3 cache. It does not
     separately identify their origins. K3 is present on both
     paths, so a K3 error shared by the two paths cancels.

     Put Φ_{t,s}=Ã_t⋯Ã_{s+1}, with Φ_{t,t}=I, and
     j_s=r_s+η_s+f_s. Iteration gives
     E_t=Φ_{t,0}E_0+Σ_{s=1}^t Φ_{t,s}j_s. Include the initial
     contribution as z_0 and set z_s=Φ_{t,s}j_s for s≥1.
     Squaring gives Σ_s E‖z_s‖²+2Σ_{s<u} E⟨z_s,z_u⟩.
     Each signed product is the sum of a centered covariance
     trace and a product of means, taken on the *propagated*
     variables. This avoids factoring out random future
     propagators. Separating j into its three sources also
     introduces their same-token and cross-token products.
     As a check, for deterministic scalar retention a∈[0,1),
     zero initial error and centered stationary r with covariance
     γ_ℓ, the steady second moment is
     (γ_0+2Σ_{ℓ≥1}a^ℓγ_ℓ)/(1−a²).
     For each positive lag ℓ the double sum leaves the factor
     a^ℓΣ_{i≥0}a^{2i}. Cauchy–Schwarz gives
     |γ_ℓ|≤γ_0 and convergence. Zero covariance is only one case.

  3. What the crossing law measures. Extend ops1 step 3 by
     retaining the covariance with the baseline residual. Fix a
     grid and let R(x)=Q(x)−x. Under A2 write d/Δ=n+f with integer
     n and 0≤f<1. As the starting phase traverses one cell,
     Q(x+d)−Q(x) takes Δn and Δ(n+1), with probabilities 1−f
     and f. Subtracting d gives V=R(x+d)−R(x), with mean zero
     and variance Δ²f(1−f). For |d|≤Δ this is |d|(Δ−|d|).
     For a broad increment whose fractional part is uniform the
     averaged variance is Δ²/6, by integrating f(1−f).
     A large increment alone gives no such result. For example,
     any integer number of steps gives V=0.

     Both x and x+d have uniform phase by A2. On each, R is
     uniform on an interval of width Δ and has variance Δ²/12.
     From R(x+d)=R(x)+V it follows exactly that
     2 Cov(R(x),V)=−Var(V). Even with small d and the predicted
     crossing frequency, the single injected residual therefore
     has the squared law in this model. Adding the crossing
     variance to the baseline variance would double-count it.

  4. Head regimes and crossover. Under A3 the total injection
     second moment is λcuΔ plus a nonnegative remainder bounded
     by Ku². This follows by conditioning on the two events.
     The first-power closure requires Ku/(λcΔ)≪1 and the
     stated rare-event probability law. A uniform final phase
     instead gives the squared law by step 3. In either case,
     A4 transfers the exponent by multiplication by the stated
     energy ratio. A width-varying ratio adds its log difference
     to the width marginal. For the paired contrast, the
     exact small-displacement condition is the weighted fraction
     of mass with |d|/Δ≪1. For a single representative u_h and
     Δ_h(b)=D_h 2⁻ᵇ, the crossover scale is
     b*_h=log₂(D_h/u_h). It is a band for a distribution of
     coordinates, and the fine-side squared closure requires
     phase mixing. For a fixed-range signed integer grid
     Δ_h(b)=D_h/(2^{b−1}−1), equality instead gives
     b*_h=1+log₂(1+D_h/u_h). Width 2 uses its actual asymmetric
     choice of codebook relative to the higher widths and its
     actual fitted factors, so neither crossover formula
     extrapolates through it.

     The full-precision-run statistic is the distribution of
     movement relative to fitted cell width. The old-tile
     movement contains (A_t−I)O_{t-1}+W_t, not just the new
     rank-one write. Compute a teacher-guided old/queue split
     from the captured controls and measure the projected
     displacement-to-spacing distribution at each width. For a
     moving grid, compare with the matching code center moved
     to the new grid as in step 5. This supplies a prospective
     crossover predictor. No statistic of full-precision
     movement alone decides the deployed exponent. Step 3
     gives one phase model at the same d and Δ for which the
     crossing and total exponents differ. Step 7 gives a
     deterministic example with no exponent. The local replay
     is needed to measure the final phase and signed products.

  5. Scale motion and feedback. For a coordinate in a common
     codebook, let g_t=r_{t,i}c_{t,j} be its new factor product
     here, with g_{t-1} the preceding one and z the previous
     integer code. Relative to its new center g_t z, the new
     pre-round coordinate has displacement
     d=[(A_t−I)O_{t-1}+W_t]_{ij}−(g_t−g_{t-1})z.
     Thus even with zero physical update the old code need
     not remain the nearest code. If scale motion mixes the
     *final* phase and clipping is negligible, step 3 gives
     the squared law. If it is subcell, keeps phases locked
     or changes the propagation gain, no squared-law conclusion
     follows from scale motion alone.

     Extend drr1's finite metadata accounting with an explicit
     scale-source contrast. On the same live pre-round tile X
     and a teacher pre-round tile X*, let g=F_b(X) and
     g_y=F_b(X*) denote the arrays of factor products. Write
     z and z_y for the codes obtained by rounding X on those
     respective arrays. The exact feedback injection is
     Q_{b,g}(X)−Q_{b,g_y}(X) =
       (g−g_y)⊙z_y + g⊙(z−z_y).
     The first term moves reconstruction centers. The second
     accounts for code switches. Both are finite differences,
     which accommodates binary16 factor jumps. The feedback
     can act multiplicatively when the scale change increases
     with the retained error. On an invariant scalar direction,
     if the feedback component is m_t e_{t-1} and the
     propagation is a_t e_{t-1}, the homogeneous error
     multiplies by ∏_t(a_t+m_t). A positive mean log absolute
     multiplier gives geometric growth in that idealized
     interval. For a tile, a one-step norm gain need not persist
     under changing erase and read directions.

     E-0158 changes the scale source while retaining the codec
     path, with Ys as its exact no-op control. It identifies
     this feedback path for GDN 19/14, 19/15, 22/12, 22/16
     and 22/17 under its DB7 switch protocol. Four are at
     width 2 and one at width 4. For 22/16 it removes 99.4%
     of measured log-norm growth, and the original growth
     eventually saturates. This is evidence for feedback in
     that interval. It does not identify a multiplier for
     each head or a divergent first-power price. A stationary
     width price requires the stability premise of step 4.

  6. Source separation and the readout. Use one common-control
     replay with the real queue. Run a shadow with identical
     controls and identical queue inputs that omits only old
     tile rounding. Subtraction gives the own-rounding error
     in step 2, including its temporal products. Replace the
     encoded queue by the corresponding unencoded queue in a
     second shadow to measure the queue path. To test fed-in
     error, repeat the local evaluation on controls captured
     from one live compressed plan and subtract the matched
     common-control result. Keep the cross product when
     squaring the sum. This is the cheapest separation of own,
     queue and fed-in terms because both captures serve all
     legal local widths. Separating other recurrent heads from
     the KV-mediated portion of f requires another intervention
     on the incoming activations or cache. A comparison of
     two full runs with different K widths alone changes the
     reference as well.

     Even a pure squared own component p_b and independent
     width-invariant floor F give a per-bit drop
     log[(p_b+F)/(p_b/4+F)] between 0 and log 4. For a drop
     of log 2 the floor is p_b/2 at the lower width. A
     constant floor at fixed head would flatten progressively
     at higher widths. Signed products or width-dependent
     upstream effects need not follow that pattern. The
     archive pools changing head populations across bands, so
     the aggregate slopes cannot exclude this explanation.

     For direction error put e=S̃−S*, u=S*/‖S*‖ and
     P⊥=I−uuᵀ. Then tan²(angle)=
     ‖P⊥e‖²/(‖S*‖+⟨u,e⟩)² when the denominator is nonzero.
     The denominator and the perpendicular fraction must
     remain controlled to transfer a state norm exponent.
     For normalized readout, write N(x)=x/s(x) with
     s(x)=(‖x‖²/V+ε)^(1/2). Its derivative is
     I/s−xxᵀ/(V s³), by the product rule. Along the chord
     of two raw reads, integrate this derivative and apply
     the fixed output gate, projection and gradient. A
     positive norm floor bounds the upper gain. A lower
     gain needs retained energy outside the radial or
     projection-null directions. If the resulting expected
     squared gain for own error is L_b and its state energy
     is M_b, the projected own error is L_b M_b by
     definition. Bounded nondegenerate L_b keeps the scaling
     order. Approximate width invariance of L_b and the
     propagation gain is required for the numerical drop.
     Changed queries and gates add terms to the live
     contrast. The JSD increase from 0.0109 to 0.0294
     under yoking in E-0158 shows why improved state
     stability alone cannot validate a readout price.

  7. Phase locking. On any fixed grid with zero as a
     reconstruction center, choose 0<u<Δ_min/2 and
     0<a<1. Start both scalar recurrences at zero and add
     u at each step. The quantized recurrence is
     Q_b(a x_{t-1}+u)=0 by induction at every tested width.
     The reference is u(1−a^t)/(1−a). Its attained squared
     error is independent of width throughout the menu.
     The repeated residual is −u with one sign. A read
     with nonzero gain on this direction can inherit the
     width-independent error. This is the locked-phase
     counterexample to transfer based on update size alone.

  8. Exact-byte exchange. The head has 16,384 values, so
     one payload bit costs 2,048 B. Widths 3, 4 and 6
     each store 128 binary16 row factors and 128 binary16
     column factors, 512 B in all. Width 2 stores four
     row factors per row and 128 column factors, 1,280 B
     in all. The eight pairs of 128-byte E4M3 vectors
     and two FP32 scales per pair add 2,112 B at each
     quantized width. Thus the reference-record sizes at
     2, 3, 4, 6 and 8 are 7,488, 8,768, 10,816, 14,912
     and 19,008 B. Fixed common overhead cancels. The
     actual table must still account for any deployment
     alignment and unchanged pivot costs. Two 3→4 edits
     and one 4→6 edit each add 4,096 B. A 2→3 edit adds
     1,280 B, so a constant payload-only upgrade ledger
     would misprice donors involving width 2.

     With 4-bit anchors (1,1,4) and exponent p, the two
     3→4 gains sum to 2(2^p−1). The one 4→6 gain is
     4(1−2^(−2p)). These give 2 versus 3 for p=1 and
     6 versus 3.75 for p=2. If only the wide head is
     in the first-power regime and both narrow heads
     are quadratic, the per-head model chooses the
     narrow pair, 6 versus 3. This reverses the common
     first-power choice. The example compares matched
     anchors. Native Eq. 8 must use its actual entries.

consequences:
  - >-
    C_h(b)=C_h(4)2^(4−b) is a candidate over bands with evidence of
    first-power projected error and a transferable 4-bit anchor.
    Eq. 8's 4-bit sensitivity is available as that anchor, but its
    proportionality to projected recurring error across heads is
    an empirical premise. A common multiplicative conversion cancels
    in an exchange. A head-dependent conversion can reverse it.
  - >-
    For a per-head price on measured bands, use
    C_h(b')/C_h(b)=[Δ_h(b')/Δ_h(b)]^{p_{h,b:b'}}
    when the injection conditions and transfer gain hold on that
    band. Include the measured gain ratio if it varies. Estimate
    actual spacing at width 2 and retain the legal width menu
    and exact per-head bytes. A single fitted p_h across a crossover
    discards the regime information that could change the allocation.
  - >-
    Own phase behavior, queue error and a fed-in floor can all occur
    in different proportions across heads. Treat the scale-unstable
    head-widths as outside the stationary law until certified at
    the relevant horizon. The scale term is a feedback path in the
    recurrence, with a distinct stability condition.
  - >-
    On identical live controls, readouts, gradients and masks, the
    full projected square with all signed terms is C_w by lup1's
    complete-score identity. The distinct proposed forecast is
    head-local, generated from a common capture before the live
    plan runs. Eq. 8 weights a candidate snapshot residual.
    Neither ops1's crossing identity nor the known signed residual
    sum alone supplies an exchange price.

does_not_imply:
  - "The archive establishes a first-power own-rounding law at every width or for every head."
  - "The 24 shared traces establish an independent-document result, or the same slope for state direction and C_w."
  - "Scale yoking improves deployed outputs or the five flagged heads all have the same threshold width."
  - "A head-local squared readout price proves additivity of loss or predicts an accuracy gain."

predictions:
  - quantity: "Paired frozen-grid error variance and total injected error variance at |d|=Δ/4"
    value: "Paired contrast 3Δ²/16. Total residual Δ²/12. Twice the covariance with the baseline residual is −3Δ²/16."
    from: "derived (step 3)"
    uncertainty: "Exact conditional moments under A2. Held-out phase frequencies and sampling error are measured separately."
    refuted_if: "An unclipped uniform-phase control with verified shared metadata misses these moments beyond sampling and arithmetic error."
  - quantity: "Per-bit drop for old-rounding energy and its projected readout under the stated gain checks"
    value: "First-power 2-fold (ln 2), squared 4-fold (ln 4), locked example 1-fold (0). Over 4→6 the corresponding log drops are 1.386, 2.773 and 0."
    from: "derived (steps 3, 4, 6 and 7), for Δ halving per bit"
    uncertainty: "Use actual Δ ratios with finite codebooks. For A3 the relative injection correction is at most Ku/(λcΔ). Add the measured log gain ratios and propagated nuisance terms before testing a live marginal."
    refuted_if: "A first-power forecast fails on a band if the reserved own-error and projected marginal intervals exclude the corrected forecast, or if the actual phase or gain checks reject its stated premises."
  - quantity: "Token-4096 log tan² at a held-out head-width"
    value: "From a training anchor at b₀, predict log tan²(b₀)−0.6931(b−b₀). The reported 311-cell held-out RMSE is 0.73, versus 1.17 flat, 1.77 squared and 1.78 native Eq. 8 ratios."
    from: "fitted (one head anchor from DB7/a/b at 4,096, fixed exponent, scored on HX1017/HG7/c/d in facts/width_law.md and facts/width_law_heldout.py)"
    uncertainty: "Held out by plan family and width, using the same 24 documents. The archive did not report a paired interval against an unconstrained fitted affine forecast."
    refuted_if: "On fresh documents the pre-frozen first-power forecast fails to beat the affine forecast or native Eq. 8 on the same cells. Any observed advantage is specific to direction until the readout is scored."
  - quantity: "Synthetic equal-byte exchange, wide upgrade gain minus two narrow upgrade gains"
    value: "+1 under common first-power, −2.25 under common squared, −3 when the two narrow heads are squared and the wide one first-power. All in 4-bit anchor units."
    from: "derived (step 8)"
    uncertainty: "Exact for the specified prices and anchor vector. No named archive heads have been shown to realize this vector."
    refuted_if: "A nominated real exchange cannot use this prediction if its measured byte increments or anchor ratios differ. A resolved opposite live sign rejects transfer of that nominated price to the measured readout."

rival:
  model: "Native GGA Eq. 8, live C_w, and a log-affine direction forecast fitted on exactly the same training head-widths."
  predictions: >-
    Native Eq. 8 gives median log drops per added bit
    1.03, 1.58, 1.47 and 1.41 across the four menu intervals.
    Archived C_w gives 0.36, 0.08, 0.41 and 0.51. The
    same-anchor quadratic control gives 1.386 per bit. Fit
    the log-affine control with head intercepts and a common
    slope using only training widths, then freeze it. Its
    archive score was not supplied.
  diverges_at: >-
    The synthetic 3→4 versus 4→6 exchange reverses the
    same-anchor quadratic choice. For native Eq. 8 and C_w,
    nominate an independently constructed legal exchange whose
    actual table margins differ before collecting live results.
    A fitted affine slope near ln 2 can match the common law
    on direction. The actual residual and readout response
    across a predicted crossover are the additional test of
    the per-head theory.

design:
  choice: >-
    Conditional per-head projected width price, with the common
    first-power anchor rule as the cheaper restricted candidate.
    No allocation is selected by S1.
  differs_from_incumbent: >-
    The candidate changes how the price at a common anchor
    changes with width. It uses repeated-rounding phase and
    propagation under shared input capture to forecast a
    marginal before a live arm is run. Exact memory and the
    legal menu enter each pricing rule.
  deciding_test: >-
    Freeze the common law, the per-head regime predictions,
    a fitted affine direction control, and the native Eq. 8
    and C_w forecasts. Use the local replay on reserved
    document pairs to measure own and projected drops.
    Then score one predeclared 4,096-byte donor exchange
    with opposing frozen predictions in the real 128-token
    cache path, at W4, K3 and equal total bytes. A resolved
    readout sign and smaller forecast error than both
    native Eq. 8 and C_w open S2. Same signs, phase or
    transfer failure, or unresolved precision leave the
    proposed width law without an allocation verdict.

obligations:
  - {what: "u_h, actual local Δ, phase distributions and A3 constants λ, c, K", check: "Capture teacher controls once and replay the legal codecs locally. Compare effective increments, final phase and crossing contrast separately.", outcomes: "A small-update ratio with quadratic total residual rejects the crossing-based explanation. Verified A3 supports first-power only over its measured band."}
  - {what: "Signed propagation and feedback terms", check: "Compare same-controls old-tile shadow, live and yoked scale evaluations, and queue shadow. Retain means, cross products and horizon dependence.", outcomes: "Width-varying transfer changes the predicted drop. Positive sustained feedback excludes the affected band from the stationary price."}
  - {what: "Anchor proportionality, readout gain and nuisance terms", check: "Compare Eq. 8 anchors against 4-bit common-control projected energy and compare common-control with live edit contrasts on reserved documents.", outcomes: "A common conversion and stable gains permit the relative price. Head-dependent gains or cancellation require the measured corrections before signing an exchange."}
  - {what: "Actual ledger and resolved rival separation", check: "Verify exact payload, factor, queue, pivot and alignment bytes and freeze the paired readout contrast before collecting fresh documents.", outcomes: "A distinct resolved feasible exchange opens S2. Otherwise keep the incumbent and retire the crossing argument as an allocator until a decision-relevant contrast is identified."}
```