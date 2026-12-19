```derivation
status: "known"
framing: >-
  refined: On the same live GGA+PW-S8 trajectory, with the same layer outputs, gradients,
  and token mask as E-0154, does explicitly retaining cross-write products change the
  score of an equal-byte exchange? Coherent rounding loss is possible, and C_w already
  includes its effect on each measured readout. A rounding-only attribution or a square
  taken after summing across readouts changes the objective. The identity settles the
  proposed coherence correction to C_w and closes K1 on that basis. It leaves the
  broader choice of a 7 MB state selector open.
feasibility:
  nearest: >-
    [STEPQuant, Proposition 1 and Appendix A.2](https://arxiv.org/html/2609.38169v2)
    gives the propagated residual sum and its cross-injection products.
    [Preserving Updates, §§2.2–2.3 and Appendix A.1](https://arxiv.org/html/2610.15709v1)
    identifies lost updates as a source of coherence and tests codec interventions
    at fixed width. [GGA+PW, §§4.2–4.3 and Appendix B.4](https://arxiv.org/html/2610.39931v1)
    gives the diagonal reference-snapshot cost and the read-before-write decode schedule.
    [PACE, §3.2](https://arxiv.org/html/2610.29545v1) treats cadence and decay under
    independent injections, an assumption that excludes the coherent runs at issue.
    [Sakr et al., Theorem 1 and Appendix A](https://arxiv.org/pdf/1901.06588) analyzes
    floating-point partial sums of independent, zero-mean, equal-variance products
    with its stated swamping model. The one-addend analogy applies to PW. Its
    variance-retention formula would require that accumulator and input model.
    The decaying, erasing, refitted-grid PW recurrence with state-dependent residuals
    has no established reduction to it.
  adds: |
    This applies the published identity to the measured score. It extends earlier/rwe1.md's fixed-input recurrence and its discussion of clamped-to-live transfer by conditioning the attribution on each plan's realized inputs. It uses the signed event products already present in earlier/cak1.md, proof steps 1 and 3.

    On a buffered head after queue fill, let X_t be the decoded old state, A_t the actual decay-and-erase map, W_t the one evicted FP8 write of age eight after propagation, and U_t = A_t X_{t−1} + W_t. Let Q_t include the actual scale refit. Then X_t = Q_t(U_t) and the proposed lost signal is L_t = U_t − X_t. Before queue fill use W_t = 0 at steps without eviction. K1's original sum of squared merge-weighted L_t values is diagonal in write time. It changes the residual trajectory and sensitivity timing relative to GGA Eq. 8. The current read uses propagated old state, recent branches and the new write before old-state rounding, so a residual injected at t first affects a later read. [facts/pi_facts.md](facts/pi_facts.md), [K1 gates](facts/gate_codex_K1.md), [GGA+PW Algorithm 1](https://arxiv.org/html/2610.39931v1#alg1).

    The deadband condition is local and conditional. For a coordinate of Δ_t > 0 in an unclipped uniform cell, put b_t = (A_t X_{t−1})_i and w_t = (W_t)_i. At the realized refitted scale, let c_t be the center of the cell containing b_t. Away from ties, the queued write is lost relative to rounding b_t on that same grid exactly when |(b_t−c_t)/Δ_t + w_t/Δ_t| < 1/2. The residual is then L_{t,i} = b_t + w_t − c_t. Remaining at the previous decoded value additionally requires that value to equal c_t. A half-cell test around the previous value therefore requires grid alignment. The sign of w_t gives the sign of L_{t,i} when b_t−c_t has the same sign or is smaller in magnitude than |w_t|. Decay and erasure enter through b_t, and changes in scale enter through both c_t and Δ_t. This same-grid condition is distinct from recomputing the scale with the write removed. Scale yoking is a published intervention on that feedback path. [Preserving Updates, §2.3](https://arxiv.org/html/2610.15709v1#S2.SS3), [Scale–State Feedback, §5](https://arxiv.org/html/2610.15139v1#S5).

    For attribution, define a shadow old state driven by the same realized A_t and W_t, starting at the same decoded state and omitting each subsequent round. Its difference from X_t is D_t = A_t D_{t−1} + L_t, with D_0 = 0 in the shadow-minus-live convention. Substitution gives D_t = Σ_{s≤t} Φ_{t,s} L_s, where Φ_{t,s} = A_t⋯A_{s+1}. This exact conditional identity requires no independent-noise or scale-stability assumption. At a raw read r the old-state contribution is a linear image of A_r D_{r−1}. For a scalar projected read with signed source contributions a_{r,s}, its squared value is Σ_s a_{r,s}² + 2Σ_{s<u} a_{r,s}a_{r,u}. In a scalar direction preserved by the erase maps, with strictly positive retention to the read and a common nonzero read factor, nonzero same-sign residuals give positive products. Their expected contribution restricted to such runs is positive if those runs have positive probability and finite second moments. The unconditional cross term also includes products outside the runs and can have either sign. A per-head check therefore needs joint signed cell offsets and increments, run lengths, and retained and read-projected lag products. A lost-update count, a marginal increment-to-cell ratio, and mean decay cannot fix the sign. Scale refits can change the residual sign, and matrix erasure and read projection can change the sign of the propagated product. The read factor or loss adjoint supplies sensitivity, so the codec alone supplies no loss-weighted head ordering.

    E-0154 measures z_{ℓ,r} = g_{ℓ,r}ᵀ(y_live−y_ref) at the actual layer output and averages Σ_{ℓ,r} z_{ℓ,r}² over the recorded tokens. The live side already reflects prior old-state rounding, queue effects, and changes in upstream activations. At the measured output, insert and subtract a shadow output computed with the same current inputs to write z = z_round + z_other. Then z² = z_round² + 2 z_round z_other + z_other² exactly. For a linear read, expanding z_round² exposes the write pairs above. For a gated or normalized output, the exact comparison uses the same output map as E-0154. The score of the complete readout is C_w by construction. A score formed from old-state rounding alone has no universal upper bound proportional to C_w, since z_other can cancel z_round. The shadow is an attribution conditional on the live controls, and omitting rounding in a fresh live run can change those controls. [E-0154 p1 reading, lines 14–15 and 24–27](facts/E-0154-p1_reading.md).

    Squaring a sequence-wide sum with one summed adjoint per write is a different aggregation. For N matched scalar read contributions z_j, 0 ≤ (Σ_j z_j)² ≤ N Σ_j z_j² by Cauchy–Schwarz. For (1,1) and (1,−1), the per-read sums of squares are both 2 and the sequence squares are 4 and 0. Any added agreement or cancellation from that aggregation is across readouts. The covariance score in C-0158 already tested a sequence-wide loss-weighted objective of this form. Its disputed exchanges moved 45% of heads, yet the full-minus-diagonal held-out sign accuracy was −0.03 [−0.17,+0.23] for whole-trace loss and +0.10 [−0.10,+0.23] for stop-weighted loss. G-0165's direction-count selector lost 14 points to GGA. Its pre-existing revival conditions require a gradient-matched win of at least two points at equal bytes or a verified direction-versus-magnitude contrast. Those results leave signed attribution possible and give no adoption evidence for K1. [E-0075, final gate](facts/E-0075_report.md#L138), [C-0158 and G-0165](facts/earlier_rejections.jsonl).
  forecast_vs_rival: >-
    Derived on identical live inputs and readout aggregation, the difference between
    the expanded complete score and C_w is exactly [0,0] in C_w units for each plan
    and each equal-byte plan gap, in exact arithmetic. The predicted number of
    reversals against C_w is zero, with ties preserved. On the E-0154 archive this
    reproduces 0.681 Spearman and the same 12 large-gap sign errors, nine shared with
    Eq. 8. Eq. 8 was 0.638, with a paired difference of +0.043 [−0.070,+0.126].
    These are archive measurements, and the identity supplies zero additional
    improvement over them. A rounding-only score has no defensible numerical
    separation or named exchange from the supplied margins and traces.
    [E-0154 p1 reading](facts/E-0154-p1_reading.md).
  inputs:
    - what: "Complete-score identity and Eq. 8 comparison"
      source: "facts/E-0154-p1.md and facts/E-0154-p1_reading.md give the live mask, score convention and reported plan comparisons. No fitted constants enter."
    - what: "Optional implementation parity check of the complete score"
      source: "check: from stored E-0154 token-by-layer contributions, sum the recorded squares and compare with the reported plan totals using the original mask and normalization. The reading reports stored contributions and leaves raw-array availability unaudited."
    - what: "Rounding-only attribution on each width's live trajectory"
      source: "check: inspect existing trace fields for signed merge inputs and decoded outputs, refitted cell boundaries, propagation and queue terms, and matched read factors. C_w arrays alone cannot recover these source components. The supplied records do not establish that those fields were saved."
  held_out: >-
    The equality applies on every untouched generic stream and every fixed legal
    equal-byte plan pair. The four 16,384-token E-0154 streams and 21 archived plans
    are retrospective implementation checks. E-0154 uses W4/K3 live deltas and
    HF W4/full-precision-KV gradients, so the equality targets that exact score.
    Independent streams and fresh locked plans would be the units for testing a
    distinct future predictor, with verdict items reserved for judging it.
  precision_needed: >-
    No statistical precision separates algebraically identical forecasts. An
    implementation check needs only a bound for matched floating-point reduction
    and storage precision. For a different predictor, E-0154's illustrative
    P50D7−G7k3 perturbation SD was 1.96 C_w units, and the closer P50D7−P50DG7
    contrast changed sign. The paired Spearman interval is archive-level and does
    not give a per-exchange precision guarantee.
  blocked_by: >-
    No GPU capture is needed for K1. The cheapest optional check is the stored
    sum-of-squares parity check. Agreement verifies the score convention.
    Disagreement beyond arithmetic tolerance calls for checking the mask,
    normalization, weights and readout location. A new adoption question would
    require a frozen per-head forecast with a resolved disagreement against both
    Eq. 8 and live C_w on a feasible equal-byte pair, followed by comparison with
    the strongest eligible per-head and intact-replay selectors at matched offline
    cost. The written K1 capture started at 4 bits, whose payload plus PW queue
    already requires 7,913,472 bytes before pivots and metadata. An eligible
    comparison needs the allowed sub-4-bit widths and actual packed accounting.
    [K1 Codex gate](facts/gate_codex_K1.md).
```