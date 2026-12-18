```derivation
status: derive
framing: >-
  refined: For a locked, independently constructed bank of equal-packed-byte
  W4/K3 Qwen3.5-4B state plans near 7 MB, when does sampled-token identity reverse
  the equally late-weighted fixed-token ranking on benchmark-free prefixes,
  and can that reversal be resolved inside 8 GPU-h? A resolved reversal would
  justify proof review and pricing the matched contest. The contest would
  separately decide whether to replace the incumbent at the 16,384-token cap.
  The premise that the incumbent scores use fixed token streams is supported.
  The development accuracy reversal establishes a misordering, with the cause
  still open. A true proxy reversal can coexist with an unaffordable screen,
  a tied verdict, or an adverse verdict. The evidence also allows an unresolved
  screen. I use an independently obtained packed plan as the common reference
  and bank center because CHARTER.md:55–63 reserves the project DP for comparison.
  Changing the reference can change the D-only ranking and must precede the lock.

feasibility:
  nearest: >-
    The symmetric identity is Kitagawa's rate/composition decomposition.
    DeCostanzo et al. A.2–A.3 supply the closest language-model assay, crossing
    token policies with forced continuation cells and auditing mediator support.
    Their occupation-completion result conditions on a/an. Huang et al. Eq. 8
    and §4.3 supply the writeback-cost baseline and PW timing. PACE Eq. 5 and
    §5.3 supply a retained-error baseline.
    [Kitagawa decomposition](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0321874)
    [Forced-token assay](https://arxiv.org/html/2612.17960v1)
    [GGA+PW](https://arxiv.org/html/2610.39931v1)
    [PACE](https://arxiv.org/html/2610.29545v1)
  adds: >-
    The decision needs a bound for the difference of two reference-relative
    scores, the scope of a headwise approximation under deployed PW and
    sampling, and a prefix-level resolution criterion. These extend tvs1
    review 2's sampler-TV analysis by pricing branch payoff differences and
    extend vsp1 review 1 §3 by restricting estimation to intact bundles and
    one sampled-token boundary per anchor. The algebraic split is established
    prior work.
  forecast_vs_rival: >-
    Compare the D-only and D+M gaps on the same nominated plans, anchors,
    suffixes, and weights. Their numerical difference is μ_M, bounded by
    ±E[sum_a w_a(TV(p_A,p_R)+TV(p_B,p_R))], with the tighter range in step 3.
    No supplied fact narrows that interval for a locked bundle. The .025 gap,
    .10 paired SD, and .005 error allowance in candidate_K2.md:22 are planning
    values. They put the single-contrast half-width at .035 for 64 prefixes,
    already larger than the illustrative gap before systematic error.
  track_record: >-
    E-0154 p1:6 forecast Spearman .91 and a +.27 gain over Eq. 8 for live C_w
    and obtained .681 and +.043 [−.070,+.126]. E-0155 p2:4 found .715 for intact
    K3 fixed-stream replay, short of its .91 confirmation line, with gain
    +.077 [−.146,+.357]. The shared assumption behind using these as replacement
    selectors was that fixed-text distortion would preserve deployment order.
    The forecasts missed their targets. The records leave the causal source of
    the misses open. Here the imposed branch response is mixed with each plan's
    own sampled-token law, and capped-answer transfer is a separate assumption.
    tvs1_review_2.md:48 reports no measured post-sampler TV for fitting or
    validation. vsp1_review_1.md:38–60 reports seed-held-out differences of
    +4.6, +5.4, and −.8 points from cap/extraction accounting versus measured
    +4.17, +5.21, and −1.04, but the accounting required full generation.
    The reviewed 32-exchange estimator had a roughly 4-point SE bound at
    64 GPU-h. cst1_review_1.md:40,50 gives no real-plan signed intervention
    forecast and rules out a sign guarantee from stopping observables alone.
    fpt1_review_1.md:60,72 found the geometric specialization overshot
    correct-finish lengths by .83–1.37K, and its 77.08% forecast matched the
    no-change rival. There is no earlier fit or held-out fact for K2's M.
  inputs:
    - {what: "Packed head widths, byte equality, old-state and queue timing, K3 and sampler parity", source: "facts/pi_facts.md and published PW timing, then a one-item packed-path parity and byte check"}
    - {what: "Post-sampler probabilities, paired branch payoffs, support residual, and interaction at the selected bundles", source: "check: shared exact-cache prefix/branch replay at locked 16–32-token anchors, using the actual sampler masks"}
    - {what: "Independent-prefix SDs, their covariance, shape error, and charged runtime", source: "check: common timed shard and matched branch/payoff replays across allowed execution shapes; use 64 independent prefixes only if the full shard fits"}
    - {what: "Proxy-to-capped-answer transfer error", source: "not observable from benchmark-free forced branches; fresh natural-generation verdict can assess transfer for a frozen pair"}
    - {what: "Incumbent and comparator artifacts", source: "facts/earlier_facts.md and facts/pi_facts.md; check packed parity, provenance and eligibility. No same-codec 7 MB PACE plan is on record."}
  held_out: >-
    Independent benchmark-free source prompts or traces after bank, reference,
    suffix rule, weights and nominations are frozen. Anchors, branches,
    seeds and shapes within a source are repeated measurements. If several
    prefixes share a source, cluster at the source. Fresh paired MATH,
    ZebraLogic and RULER-hard items are verdict units only.
  precision_needed: >-
    Resolve both signs in step 5, with prefix sampling error plus support and
    execution allowances. In the candidate's one-contrast illustration the
    strict planning requirement is at least 197 independent prefixes and
    8 GPU-h allows at most 146 GPU-s per prefix with zero fixed cost.
    Neither the matched bundle SD nor this marginal cost is in the packet.
  blocked_by: >-
    Deployment remains parked. The cheapest potentially decisive check is a
    timed, parity-matched benchmark-free shard with signed paired D and D+M
    gaps, support accounting, and matched shape contrasts. A TV or interval
    exclusion closes the tested bank. Resolved opposite signs at affordable
    precision keep the candidate open for review. A wide interval, unresolved
    shape shift, absent eligible reference, or over-budget projection leaves
    the replacement unresolved.

model: >-
  Let b be a static vector of head widths in {2,3,4,6,8}, with W4, K3, PW-S8,
  and the packed byte budget fixed. For calibration source X and anchor a,
  run the shared prefix from its start with b; call the deployed sampled
  next-token law p_b. For each token v used by either law, start from b's
  own pre-token cache, impose v, and feed the same prescribed suffix for
  that anchor to every plan for up to 128 tokens. Y_b(v) in [0,1] is mean
  thinking-continuation probability at the locked suffix probes, with zero
  further thinking pressure after the specified thinking exit. Use a fixed
  probe denominator including those zeros. The branch is imposed once;
  the suffix is forced. Use the same nonnegative anchor weights summing to
  one per source, with twice the raw weight after token 4,096. Write ⟨f⟩ for
  E_X sum_a w_a f(X,a), and F_b=⟨p_b·Y_b⟩. Smaller values are preferred.
  Relative to fixed R define d_b=⟨(p_b+p_R)·(Y_b−Y_R)/2⟩ and
  m_b=⟨(p_b−p_R)·(Y_b+Y_R)/2⟩. The intact-plan cost is d_b+m_b.

assumptions:
  - {id: A1, statement: "Plans use the same W4 and K3 formats and sampler configuration, their own native cache values, PW-S8 with one old-state re-encode per decode step, and measured equal packed bytes.", basis: "This is the operating point in task.md and the deployed readout in pi_facts.md:2.", check: "Compare packed and probe logits, cache and queue snapshots, sampler masks and bytes on a smoke item. A cadence or parity failure invalidates deployment interpretation."}
  - {id: A2, statement: "The prefix population, suffix and terminal convention, anchor weights, and support estimator are fixed independently of held-out results. Replays use each plan's own cache history and a common branch definition.", basis: "Crossed token-policy cells compare codec effects with token identity held fixed.", check: "Audit branch and prefix hashes, masks and remaining cap, including exit and EOS cases. A disagreement changes the estimand."}
  - {id: A3, statement: "Only for the Taylor claim, the effective perturbation path is twice differentiable with bounded second derivatives at all invoked operations, including branch probes, fixed sampler masks, and terminal classification. Quantizer errors are treated as injected write innovations on this path, or the real path stays on a regular branch with the same first derivative.", basis: "A local sensitivity is meaningful on stable masks and execution branches.", check: "Audit mask and rounding transitions and compare two perturbation scales. A crossing or a large residual removes the Taylor approximation; the finite branch identity still applies."}
  - {id: A4, statement: "Held-out source clusters are independent under the locked sampling scheme. The execution-error allowance covers the score contrasts over the declared shapes, or the estimand is explicitly a single locked shape.", basis: "Pairing removes shared variation, while the packet reports batch-shape risk.", check: "Replay matched plans and branches at the allowed shapes with duplicates. Instability above the allowance prevents a shape-robust conclusion."}
  - {id: A5, statement: "For a deployment sign claim only, natural capped error contrasts satisfy R_cap(A)−R_cap(B)=β(F_A−F_B)+r_AB, with β>0 and an independently justified bound on |r_AB|.", basis: "Late state repair motivates checking long-generation sensitivity. It does not identify β or bound the error.", check: "On fresh paired natural generations, a resolved opposite order falsifies sign transfer for that pair. Tighter numerical claims require an independently specified β and error bound."}

statement: >-
  Under A1–A2, the difference between the two selectors' A-versus-B gaps
  is m_A−m_B. If the direct gap g_D=d_A−d_B is positive, the fixed-suffix
  ranking reverses exactly when m_A−m_B<−g_D. Step 3 bounds that condition
  using only the two reference-relative TVs and branch ranges, with an exact
  selected-bundle interaction correction. Under A3, D and M are generically
  first order in propagated error. The finite objective admits no general
  context-independent head table. The 8 GPU-h feasibility of the proposed
  bank is conditional on step 5, and capped accuracy is conditional on A5.

proof: |
  1. Follow the deployed recurrence. Suppress head and plan indices. In
     column-key orientation let L_t=γ_t(I−β_t k_t k_tᵀ) and B_t=β_t k_t v_tᵀ.
     Let O_{t−1} be the decoded old matrix and (u_j,v_j) the recent stored
     vector pairs. At step t, propagate O⁻_t=L_t O_{t−1} and u⁻_j=L_t u_j,
     and form the new write B_t. The current logical read matrix is
     U_t=O⁻_t+sum_j u⁻_j v_jᵀ+B_t. Read U_tᵀq_t. If the incoming queue is full,
     merge its oldest propagated pair into O⁻_t after that read. Denote the
     merge by E_t, zero until full. Store O_t=Q_{b_h}(O⁻_t+E_t) once and store
     the eight newest pairs through the native queue codec. The published
     order is read, age-out merge, old-state re-encode. Queue age-out retains
     the contribution in the old state and does not remove context. The
     first PW state comes from the native prefill path. [GGA+PW §4.3.2](https://arxiv.org/html/2610.39931v1)

     Write e_t^b=Q_{b_h}(L_t^b O_{t−1}^b+E_t^b)−(L_t^b O_{t−1}^b+E_t^b).
     Subtract the reference equations to obtain exactly
       δO_t=L_t^R δO_{t−1}+δL_t O_{t−1}^b+δE_t+δe_t.
     Iteration propagates each of the last three terms by the product of
     subsequent reference L matrices, plus the propagated initial error.
     The queue difference includes propagation, birth, and storage errors
     in its vector pairs. For each rank-one read or merge term the exact
     difference is δu v_Rᵀ+u_R δvᵀ+δu δvᵀ. The raw read difference is
     δo=δUᵀq_R+U_Rᵀδq+δUᵀδq. Thus a new old-state rounding error reaches
     later reads through the persistent state. Its current-step read has
     already occurred.

     For one head of dimension d, let s=(||o||²/d+ε)^(1/2) and let z be
     the input-dependent gate. With norm weight a, the gated output is
     a⊙z⊙(o/s). Its differential is
       a⊙[z⊙(I/s−ooᵀ/(d s³))δo+(o/s)⊙δz].
     In the radial direction the RMS derivative is suppressed by ε/s²
     relative to the uncorrected factor 1/s. The downstream W4 network
     and K3 write/read path map these head outputs to logits. K3 fixes the
     codec and allocation; states can still move the K3 payload. A1 keeps
     this path in both the original prefix and the replay. Imposing v
     changes the next input and therefore the next L, B, read/gate and
     K3 writes. Each crossed cell evolves these from its own cache.
     [Deployed readout record](facts/pi_facts.md#L2)

  2. At an anchor the expected proxy after drawing v once is p_b·Y_b.
     Expanding the two half-sums gives
       p_b·Y_b−p_R·Y_R
         = p_R·δY+δp·Y_R+δp·δY
         = (p_R+δp/2)·δY+δp·(Y_R+δY/2).
     The first summand in the last line holds the token law common within
     the comparison. The second varies that law with common branch payoffs.
     Each gets half the policy-by-response product. A2 and linear averaging
     give d_b+m_b=F_b−F_R.

     Under A3, let e be the vector of injected writeback deviations over
     the finite prefix and branch horizon. Differentiating the recurrence
     and readout in step 1 yields δlogits=J_z e+O(||e||²), with J_z mapping
     through the native downstream path, and δY=J_Y e+O(||e||²).
     For a fixed active softmax mask and temperature T>0, differentiate
     normalization on that mask to get
       J_p=(diag(p_R)−p_R p_Rᵀ)/T.
     Substituting gives D=p_R·J_Y e+O(||e||²) and
     M=Y_R·J_p J_z e+O(||e||²) per anchor. The policy-by-response product
     is quadratic. Either linear coefficient can vanish. For squared
     teacher-forced displacement the direct loss can itself be quadratic.
     A constant deployed sampler within a cell, including greedy with
     a stable winner, gives M=0 exactly there. At top-k, top-p, greedy,
     codec or terminal boundaries, the smooth path may fail. In particular,
     a token entering or leaving a retained set can carry finite mass.
     The exact finite equation still holds; a uniform first-order rate
     across such boundaries does not follow.

     If the token law is frozen and Y is replaced by the specified
     teacher-forced distance functional, the total is that functional's
     reference-relative gap. For K2's actual Y it is instead a fixed-law
     thinking-proxy gap. Eq. 8 is recovered as a different direct surrogate
     by taking the single-write teacher-forced loss sensitivity and imposing
     a diagonal quadratic risk model. Squaring g·e and discarding cross
     terms gives sum_j g_j² e_j²; averaging with the published factor
     1/(2N_h), gradients and snapshots gives Eq. 8. Uncorrelated,
     mean-zero coordinate errors would justify dropping the cross terms
     in expectation for fixed g. Freezing the sampler alone leaves the
     signed K2 payoff and all live writeback interactions in place.
     [GGA Eq. 8](https://arxiv.org/html/2610.39931v1)

  3. Define g_M=m_A−m_B and g_F=g_D+g_M=F_A−F_B. If g_D>0, D selects B
     in this comparison and the intact proxy selects A exactly if
     g_M<−g_D. The mirror condition follows by swapping A and B.
     For any probability laws p,q and bounded f, the positive and
     negative parts of p−q each have mass TV(p,q). Subtracting min f
     therefore gives |(p−q)·f|≤osc(f) TV(p,q). With
       r_i=osc_v[(Y_i(v)+Y_R(v))/2],  i=A,B,
     the triangle inequality yields
       |g_M| ≤ H_AB = ⟨r_A TV(p_A,p_R)+r_B TV(p_B,p_R)⟩
             ≤ ⟨TV(p_A,p_R)+TV(p_B,p_R)⟩.
     A valid upper bound H_AB≤g_D excludes a strict reversal. A larger
     upper bound only makes reversal possible. For example, p_A=p_B=p
     leaves g_M=⟨(p−p_R)·(Y_A−Y_B)/2⟩, which can be nonzero at zero A/B TV.

     To account for the heads in a selected bundle S, at its actual
     starting allocation define Δ_h f for a single head edit and
       I_f(S)=f(b^S)−f(b)−sum_{h∈S} Δ_h f.
     This is an exact residual for f=d,m or F. If intermediate single
     edits are illegal under the byte rule, form the expansion with
     elementary byte-neutral exchanges, or measure the intact contrast
     alone. For edits from B to A the reversal requires
       sum Δ_h m+I_m(S) < −[sum Δ_h d+I_d(S)]
     with the bracket positive. Telescoping the edits in any fixed order
     shows that I_f sums the change of each edit's marginal caused by its
     predecessors. If all relevant mixed second differences for h,k are
     bounded in absolute value by κ_hk on the edited face, expand each
     marginal back to the starting allocation one predecessor at a time.
     This gives |I_f(S)|≤sum_{h<k in S} κ_hk. Without such bounds, replay the
     bundle as one plan. Singleton uncertainty does not bound I_f.

  4. In the smooth frozen-reference linearization, suppose the injections
     for head h and width b_h are the reference-context vector e_h(b_h).
     Embedding that vector in the full source of innovations gives the
     conditional table
       m_h(b_h;R)=⟨Y_Rᵀ J_p J_{z,h} e_h(b_h)⟩,
       d_h(b_h;R)=⟨p_Rᵀ J_{Y,h} e_h(b_h)⟩.
     Linearity gives the corresponding first-order sum. Measuring it
     would need native residuals for each measured head-width candidate
     on the same captured reference snapshots, a sampler policy and
     branch payoffs per anchor for the policy term, and reverse sensitivity
     through the captured prefix or differentiated fixed-token branch
     replays for the direct term. A single scalar reverse pass at an
     anchor can share the policy adjoint across heads for that anchor.
     Crossed branch payoff evaluation and codec residual capture remain
     charged work. Neither head-context invariance nor a small selected-plan
     remainder follows from a reference derivative.

     A counterexample needs only two token logits. Let the logit
     difference be ℓ+x+y, with independent head edits x and y. Keep the
     same payoff Y(1)=1,Y(0)=0 under all edits. Then d=0 and
     m(x,y)=σ(ℓ+x+y)−σ(ℓ). At ℓ=−1 the mixed derivative is
     σ(ℓ)(1−σ(ℓ))(1−2σ(ℓ))>0. Integrating it over a small positive
     rectangle gives a nonzero mixed finite difference. An additive
     head table would give zero. Each edit can be balanced by a partner
     of equal byte cost with zero readout effect, so imposing the byte
     rule does not rescue additivity. Plan-dependent branch payoffs and
     shared cache transitions allow further interactions. The smallest
     exact decision unit is an intact allocation contrast, including an
     elementary byte-neutral exchange priced at a specified background.
     A whole candidate bundle must be repriced at its selected allocation.

  5. For support T evaluated at an anchor, retain original post-sampler
     probabilities. For i versus R, the omitted absolute D is bounded
     by sum_{v∉T}(p_i+p_R)/2, using |Y_i−Y_R|≤1. Center the common M
     payoff at 1/2, which leaves the full dot product unchanged since
     sum(p_i−p_R)=0. The omitted absolute M is then at most
     (1/2)sum_{v∉T}|p_i−p_R|. Average these bounds with the locked
     weights and add across A/R and B/R for the two reference contrasts.
     With common T, g_F can also be evaluated directly using
     p_A·(Y_A−1/2)−p_B·(Y_B−1/2) and has a direct tail bound
     (1/2)⟨sum_{v∉T}(p_A+p_B)⟩. These are worst-case bounds on omitted
     support. If randomizing instead, draw each required marginal from
     its actual law, evaluate its crossed payoff, and retain the
     appropriate population weights. Common random numbers may pair draws.
     One coupled draw's two tokens do not constitute a bounded-tail
     deterministic truncation.

     Per independent source let Z_D,Z_M be the weighted paired contrasts
     and Z_F=Z_D+Z_M. With exact branch sums,
       Var(Z_F)=Var(Z_D)+Var(Z_M)+2 Cov(Z_D,Z_M).
     If the support cells are estimated with r independent conditional
     draws of the whole paired estimator per source, then for k=D,F,
       s_k²=Var(E[Ẑ_k|X])+E[Var(Ẑ_k|X)].
     For an average of r identically distributed within-source
     conditional draws the second term is the one-draw term divided
     by r. The conditional covariance likewise enters the F variance.
     Dividing by n gives the sample-mean variance under A4. Extra
     anchors and seeds on a source can reduce within-source variance or
     define its score more precisely; n still counts independent sources.

     Let b_k be the sum of the appropriate support allowance and the
     execution allowance for contrast k. The latter concerns the actual
     paired scores under the allowed shapes. Identical-plan reruns detect
     a floor, and actual A/B/R replays across shapes are needed to bound
     plan-by-shape shifts over the declared scope. A mean-zero randomized
     shape error may enter the variance if that shape distribution is the
     estimand. A systematic shift belongs in b_k and stays as n grows.
     The E-0117 KL floor and E-0128 p76 distance SE use different outcomes
     and do not estimate either b_D or b_F.

     With simultaneous half-widths h_k the empirical certificate is
       ĝ_D−h_D−b_D>0  and  ĝ_F+h_F+b_F<0,
     or the mirrored pair. Use two prespecified directional bounds after
     nomination, or account for both orientations and any bank-wide
     inference. For planning with h_k=z_k s_k/√n and expected positive
     sign distances g_D and −g_F, require
       n > max{(z_D s_D/(g_D−b_D))²,
               (z_F s_F/(−g_F−b_F))²},
     with both denominators strictly positive. This is a target
     half-width calculation. A powered normal approximation adds the
     desired power quantile to each z, with the error probabilities
     allocated across both signs. For a finite-sample alternative, for
     independent bounded prefix scores of range length L_k, Hoeffding
     gives a one-sided h_k=L_k√[log(1/α_k)/(2n)] by solving its tail bound.
     Exact or deterministically truncated prefix contrasts have range
     lengths at most 4 for D and 2 for F; check the range separately
     for a randomized estimator.

     For .025 sign distance, .005 allowance, s=.10 and z=2.8, the
     strict one-contrast planning condition is n>196. At n=64 the
     sampling half-width is .035 and the total allowance is .040.
     For fixed cost C_0 GPU-h and measured marginal cost c in
     GPU-s/source, n_max=floor(3600(8−C_0)/c) at constant throughput.
     At n=197 this allows at most about 146 GPU-s/source before
     overhead. For separate nomination and validation phases, charge
     both phase costs and use the phase-specific n and c. The validation
     n in the sign certificate excludes the nomination sources.
     The record supplies no matched c, s or b for this comparison.

  6. The crossed continuation is a controlled intervention. F averages
     one native sampled token at each fixed anchor, followed by an
     imposed suffix, across a prescribed distribution of anchors.
     Natural generation changes both the future visited prefixes and
     the subsequent sampled tokens, and correctness can differ even
     among answers that finish by the cap. Write
       Accuracy_cap(A)−Accuracy_cap(B)=−β g_F−r_AB
     under A5. If |r_AB|≤ρ_AB, a negative g_F guarantees a positive
     accuracy difference only when β(−g_F)>ρ_AB. To predict a gain of
     at least .05, require β(−g_F)−ρ_AB≥.05. The same logic applies
     to finishing-by-cap with a separately defined error, slope and bound.
     For example, two branches can have identical short thinking-pressure
     and finishing laws while one eventually answers correctly and the
     other finishes with a wrong answer. Exchanging their correctness
     reverses the mediated accuracy effect with all proxy observations
     fixed. This extends the stop-versus-continue impossibility in
     cst1_review_1.md:40 to token identity and addresses the unvalidated
     transition and transfer conditions in fpt1_review_1.md:67.

consequences:
  - >-
    Answer (a) is mathematically possible. The observed packet supports
    no GPU contest yet. A bank-wide bound that excludes reversal with
    uncertainty supports (b) for that bank. If precision is insufficient,
    only the feasibility branch of (b) applies and the mechanism remains
    unresolved.
  - >-
    Compared with vsp1, this assay integrates or pairs a single sampler
    decision and prices a small number of intact bundles, omitting the
    noisy inversion from full outcomes to head prices. It reuses shared
    prefixes for short branch replays. These changes can reduce the cost
    per comparison, at the price of an unvalidated transfer term. No
    supplied rate measures that saving on the packed K2 path.
  - >-
    A valid screen requires legal 16–32-token probe anchors, native
    write cadence and packed parity, independent sources, and an
    independent bank. A common TV test can exclude a reversal. Promotion
    requires actual signed branch-payoff gaps. The gate's +5-point MATH,
    −5-point ZebraLogic and −3-point RULER-hard lower-bound rules remain
    verdict criteria.

does_not_imply:
  - "A TV magnitude supplies no direction for M, and a development-plan misordering gives no calibrated M value."
  - "A proxy reversal gives no signed capped-accuracy forecast against the direct selector, Eq. 8 DP, published GGA+PW, PACE, or an eligible frozen artifact without comparator-specific transfer information."
  - "The 64-prefix proposal and published codec results do not certify this screen or the complete matched-byte contest."

predictions:
  - quantity: "Increment of branch scoring over the direct gap on a locked pair"
    value: "μ_M in [−H_AB,+H_AB]; exactly 0 under identical A/B/R sampled policies, or under token-flat averaged branch payoffs for each reference contrast"
    from: "derived (steps 2–3)"
    uncertainty: "The packet has no matched H_AB. This is a conditional numerical bound and an exact null, with measured truncation and shape allowances required for a check."
    refuted_if: "A held-out paired estimate with its full error allowance exceeds the calculated bound, which would falsify assay parity or the stipulated assumptions."
  - quantity: "Resolution of the illustrative .025 sign gap"
    value: ".035 sampling half-width at 64, .040 with .005 systematic allowance, and at least 197 independent prefixes for one sign at z=2.8"
    from: "derived (step 5), using judgment inputs from candidate_K2.md:22"
    uncertainty: "Capacity illustration. No branch-payoff parameters can be fitted on the supplied facts, and no independent matching observation is available for a numerical forecast test."
    refuted_if: "The planning application changes if the independent shard measures different sign gaps, paired variances, execution errors or timings."
  - quantity: "MATH replacement threshold at 400 fresh items under the candidate's planning model"
    value: "About 7.8 percentage points of simultaneous half-width at .20 discordance and z=3.5, requiring about +12.8 observed for a +5 lower bound"
    from: "derived from paired binary-difference variance using judgment inputs from facts/gate_codex.md:28"
    uncertainty: "Near-zero gap planning approximation. Actual discordance and item-level uncertainty must be measured. The +5 margin is a decision threshold."
    refuted_if: "Paired verdict precision differs from the planning calculation after substituting the measured discordance and simultaneous critical value."

rival:
  model: >-
    The strongest mechanism control is intact-plan, equally late-weighted
    D-only scoring on the same bank, reference, crossed branch cells and
    support protocol. Deployment comparators are the unchanged Eq. 8 DP,
    faithful published GGA+PW if distinct and eligible, a same-codec PACE
    ranking built from measured width-dependent one-round energy and the
    actual old-state cadence, and eligible frozen plans.
  predictions: >-
    On a nominated pair with g_D>0 the direct rival prefers B with gap
    g_D. The branch model prefers A only when g_F<0. Published matched-rate
    results provide priors for their settings. No same-codec 7 MB PACE
    ranking or branch-aware accuracy point forecast is supported here.
  diverges_at: "Both signed inequalities in step 5 hold on the independent prefix set for the frozen nominations."

design:
  choice: "None for deployment. The derivation fixes a whole-bundle screen and supplies no warranted headwise DP replacement."
  differs_from_incumbent: >-
    Use a recoverable, benchmark-independently chosen packed reference whose
    provenance is independent of the comparator DP. Before scoring, lock
    the bytes, head-only bank, nonpivot disjoint 3↔4 swaps, bundle sizes,
    16–32-token anchors, and the intervention protocol. The direct and
    branch selectors nominate at most one plan each from that same bank.
    Both use the same suffix cells and timing weights. The second adds M.
    Freeze a deterministic tie rule and test the nominated pair on
    independent prefixes.
  deciding_test: >-
    Conditional on review, time a common packed shard and price all
    required replays, shape checks, and eligible artifact builds. The
    smallest falsifier is a TV/uncertainty exclusion for the locked bank,
    or a signed held-out gap that excludes the nominated reversal. Open
    the matched natural-generation contest only after opposite signs
    resolve within the 8 GPU-h screen and the complete slate fits 64 GPU-h.
    Keep the charted cap, pair by fresh item, deduplicate identical
    artifacts and apply the simultaneous MATH and guardrail criteria
    against all eligible arms. No signed deployment prediction is
    supported by the current inputs.

obligations:
  - {what: "Reference provenance, packed equality and native cache path", check: "One-item smoke using actual snapshots, sampler masks, queue timing, bytes and pivots, with full native internal cadence at allowed probe strides.", outcomes: "Pass fixes the operating point. Missing legal provenance or parity parks the bank."}
  - {what: "g_D, g_M, g_F, H_AB and bundle interaction", check: "Evaluate same-prefix intact plans and only the elementary edits required for an interaction claim at the selected background. Bound tail mass from original sampler probabilities.", outcomes: "A bound below the direct gap excludes reversal. Resolved opposite signs establish a short-proxy reversal. A large interaction invalidates a singleton-based price at that allocation."}
  - {what: "s_D, s_F, covariance, shape allowances, throughput and comparator cost", check: "Common timed shard with identity controls and matched actual-plan shape contrasts. Freeze the required independent-prefix count before validation.", outcomes: "Affordable precision allows review of the held-out test. A larger demonstrated signal, lower replay cost, or smaller validated floor is needed to reopen an unaffordable implementation."}
  - {what: "A3 local smoothness and remainder", check: "Check actual sampler masks and local perturbation scaling only if a headwise approximation is proposed.", outcomes: "Use the table only with a remainder smaller than the selected exchange gap. Otherwise use the intact-plan score."}
  - {what: "A5 transfer to finishing and to correct answers by 16,384", check: "Compare the frozen prediction with paired natural generation, recording finish, correctness and cap as distinct outcomes.", outcomes: "A resolved opposite order rejects sign transfer for the pair. A proxy reversal with a verdict tie leaves the proxy finding intact and supplies no replacement decision."}
```