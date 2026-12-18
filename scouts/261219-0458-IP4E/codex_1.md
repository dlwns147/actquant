```first_pass
first_pass:
- question: "At 7 MB, should a head gain a bit when its own scale feedback suppresses later writes enough to change the precision choice and recover at least 2 percentage points of capped reasoning accuracy?"
  source: "Frontier rows 1–3. E-0142 p1, observations line 2: the same layer-29 2-bit head is the largest outlier in 98.5% of 201 traces, with a median norm ratio of 3,824 at token 4,096. The head has no isolated intervention. arXiv:2610.15139 §§5, 8: removing scale feedback eliminated runaway but recovered only 1.82 of 5.39 excess nats."
  rival: "The strongest scale account predicts that a live scale can sustain the inflated state, while much of the functional loss survives with the feedback cut. Eq. 8 prices a single writeback on a reference trajectory. PACE prices retained distortion by decay. Neither predicts which head regains its response to a fresh write when the feedback path is cut."
  test: >-
    Import the amplitude-return law from recursive digital filters. Let X_t=A_t O_{t-1}+E_t, where A_t
    applies decay and delta erase and E_t is the transformed write leaving the eight-pair queue. The
    deployed old state is O_t=D_b(c_b(X_t),s_b(X_t)); readout uses the old state plus the live queue with
    the paper's read-before-merge timing. For a group with scale s_{t-1}>0, its exact amplitude multiplier
    is L_{t,b}=s_b(A_t O_{t-1}/s_{t-1}+E_t/s_{t-1}), with the scale metadata's actual rounding applied
    to the resulting scale. Use the product of recorded multipliers to predict persistence of an
    amplitude perturbation. The filter law's fixed coefficients and periodic forcing break here.
    On identical captured chunks, compare live scales with scales supplied by a separate, unperturbed
    PW-S8 trajectory, using the same seed, erase, writes and queue. Yoking is a diagnostic intervention.
    For each width use C_h(b)=mean clip_[0,1](R_yoked-R_live), where R is the response along the reference
    post-RMS tangent direction of a real queue write, divided by that write's observable FP32 response.
    Drop zero-response probes by a common, width-independent numerical rule. Log saturation and the
    first-step rounding residual so a yoke benefit caused by clipping or an immediate grid change
    cannot establish persistence. Require the predicted amplitude divergence and write-response loss
    to follow the pulse on held-out chunks. Normalized write responses that persist after the yoke
    favor the residual-loss account, even if the norm collapses.
    First offer layer 29's recorded 2-bit outlier 2→3 and take 3→2 from the cheapest legal donor
    according to this score, under the shared exchange rule below. Stop if a brief stored-data replay
    shows that the outlier's norm falls without recovering write response, or if the prospective
    exchange fails the resolution check. The packed contest below decides deployment.

- question: "At 7 MB, should heads gain precision when later writes expose previously invisible radial error, with enough gain to reverse a head-width exchange and recover at least 2 points of capped reasoning accuracy?"
  source: "Frontier rows 1–3. E-0142 p1 and observations line 4: a late precision-plus-reconstruction bundle recovered 29.9 points, and RMS normalization cancels an aligned readout error up to epsilon. The radial-error rejection requires a later-write price and a distinct exchange against Eq. 8 and C_w."
  rival: "STEPQuant propagates additive state error through the recurrence and prices readout impact. Its published price does not distinguish two aligned errors of equal size whose future reads contain very different transverse writes. The strongest competing explanation of the reconstruction result is continued rounding bias, supported by arXiv:2611.12127 §6."
  test: >-
    Import the scale quotient from statistical shape analysis. On a captured mixed-width
    trajectory, project the actual old-state rounding defect at candidate width b onto the full state
    S_t: a_{t,b}=<Q_b(X_t)-X_t,S_t>/||S_t||_F². Hold the queue and codec fixed for the allocation.
    For the pulse diagnostic only, add ±a_{t,b} S_t to the full mathematical state at a snapshot,
    preserving the queue ages. At a later query, let x=qᵀΦS_t, z=qᵀΣΦW be the read contributions
    from that snapshot and subsequent writes, and y=x+z. Here Φ multiplies captured decay/erase
    operators and W includes the stored PW writes at their actual read timing. For zero RMS epsilon,
    the derivative of N((1+a)x+z) at a=0 is -sqrt(d) P_y z/||y||, where
    P_y=I-yyᵀ/||y||². It follows by differentiating the normalization and using P_y x=-P_y z.
    The scale quotient is valid for the immediate read. The affine injection of later writes breaks
    its invariance. Use finite differences with the actual epsilon, gate and output projection to
    price C_h(b)=mean clipped fractional attenuation of the projected later-write response
    caused by a_{t,b}, using the signed component along the clean innovation. This prices lost
    response to a specified write rather than aggregate readout MSE. The analytic transport
    assumes a common subsequent rounding residual; check that assumption with exact live-codec
    pulse pairs. A same-token read and a replay with the later writes removed are controls. Compare
    equally sized radial pulses on continuations with large versus small P_y z, matched on Eq. 8
    and frozen C_w. The predicted signature is zero immediate effect up to epsilon, followed by
    the signed change along the later innovation. A change reproduced with writes removed or absent
    on the exact codec rejects the price.
    Offer 2→3 to the eligible 2-bit head with the largest resolved gain in later-write response,
    funded by 3→2 on a same-layout head with little conversion despite comparable radial error.
    Require Eq. 8 and frozen C_w to prefer the original widths and apply the shared contest.

- question: "At 7 MB, should a bit protect heads where successive queue merges jointly switch a rounding code and erase a resolvable write response, enough to recover at least 2 points of capped reasoning accuracy?"
  source: "Frontier rows 1–3. E-0154, observations lines 8–9: a rounding-size change to one 16-token chunk roughly doubled the live score, while exact repeats matched bitwise. drr1 found valid code-reuse margins that moved no width. arXiv:2610.15709 §2.3 reports lost parameterwise updates; it leaves open interactions across successive PW merges."
  rival: "The strongest alternative is coherent loss of individual small writes, as in arXiv:2610.15709 and arXiv:2611.38968 §7. A sum of individual-write effects predicts no mixed response to two pulses. The switching model predicts a finite jump at a jointly crossed rounding boundary, including when each pulse alone leaves the code unchanged."
  test: >-
    Import guard and reset sensitivity from hybrid robotics. PW-S8 switches at discrete token
    times and can cross several discontinuous rounding guards at once, so use finite branch
    differences instead of continuous-time saltation matrices. For two observed successive
    queue departures, form four copies of the actual map T_{t,b}(O;E)=Q_b(A_t O+E),
    starting from the same captured state and using each departure's observed increment with
    and without its pulse. Follow all four copies through the next scheduled read. Let J_b be
    the projected, gated, post-RMS response r_11-r_10-r_01+r_00. Record whether a code differs in
    the joint arm while the individual arms stay on the reference branch at the relevant merge.
    Price C_h(b)=mean clip_[0,1](-<J_b,u>/||u||²) on those events, with zero on the other eligible
    pulse pairs; u is the clean projected response to both writes. Subtract the mixed response
    obtained with rounding codes held fixed and scales still recomputed, before clipping.
    This removes smooth normalization and scale-only interactions from the contrast. Also run
    the four arms with common yoked scales as a diagnostic. A code-switch account predicts
    an adverse mixed response that survives the yoke on jointly crossing pairs, exceeds
    the fixed-code control, and largely disappears at the promoted width. The scale-feedback
    account predicts that the yoke removes the advantage. An individual-write account
    predicts that separate pulse responses explain the joint arm. A same-merge control
    checks whether the effect requires history across queue departures.
    Offer 2→3 to the eligible 2-bit head with the largest resolved loss of joint-switch damage
    when promoted, funded by 3→2 on a same-layout head whose single-write losses are comparable
    but whose joint-switch price is low. Apply the shared exchange and packed contest.
```

**Shared decision contract**

- **Equal bytes.** Start from the frozen 7 MB Eq. 8 head-DP plan. A same-layout \(2\to3,\ 3\to2\) exchange preserves the width inventory, payload, scale metadata, pivots and PW queue bytes. Verify packed alignment and scratch at the measured peak. For each candidate, lock the first feasible pair for which \(C_i(2)-C_i(3)>C_j(2)-C_j(3)\), while Eq. 8, frozen \(C_w\), and PACE’s head order evaluated on the shared codec favor the original allocation. Choose using calibration data only. The records identify the layer-29 recipient for the first candidate but supply no verified donor or exchange margins. Each proposed exchange is therefore a condition to establish on the stored width table and calibration replay.
- **Resolution.** For each frozen pair, measure the difference of its two promotion gains on independent held-out traces, paired by trace. With clipped per-head prices in \([0,1]\), the exchange contrast lies in \([-2,2]\). At 24 traces the distribution-free simultaneous 95% Hoeffding half-width for three contrasts is \(2\sqrt{2\log(120)/24}\approx1.26\) price units. That floor makes small margins undecidable by this bound. Use paired trace-level intervals to estimate achievable resolution and disclose their sampling assumptions. Add any verified approximation remainder to the interval before requiring a positive lower bound. Affine arithmetic carries the **same** amplitude uncertainty through erase, merge and read within a verified code region. Split or use exact finite branches at a guard. The shared-symbol enclosure is conditional on the captured inputs and certified regions. It cannot supply a population or accuracy bound. For the stored DB7/HG7 plans, compute the itemwise union of correct answers minus DB7 accuracy as a hindsight upper bound for switching between those two plans. Their 53.5% versus 46.7% development result is a 6.8-point observed gain within that comparison. It neither bounds arbitrary new exchanges nor establishes their fresh-item gain.
- **Cost.** Use the captured late chunks first for the outlier and donor checks. For a full table, stream 24 independent benchmark-free 256-token windows, with actual mixed-plan snapshots and anchors every 16–32 tokens. Inside each window the PW-S8 recurrence still merges and requantizes at every deployed decode step. Five widths across 768 heads are 23.6 million head-steps per replay arm. Six arm-equivalents per candidate give a conservative 142 million head-steps, about 39.3 GPU-hours at 1,000 head-steps/s. That is a planning estimate excluding capture, baseline fitting and the verdict. Time the stored-data pilot and commit the full experiment only if all costs fit 64 GPU-hours. This is an offline calibration expense. The packed allocation changes only head widths.
- **WIN.** Compare the frozen candidate allocation on fresh paired MATH and ZebraLogic with the 16,384-token cap, fixed W4/K3, actual cache path and measured peak memory. Record capped accuracy as the verdict and cap hits as a diagnostic. Compare against Eq. 8 head DP, the published GGA+PW allocation rule, and frozen \(C_w\) on the same codec. Include released STEPQuant allocation with PW and native PACE where faithful runs are feasible at the same peak. First reproduce the closest published rows within a predeclared tolerance and record any recipe deviations. PACE’s published 4B points are 5.03 and 6.44 b/value, above the 4.45-b/value target. A transplanted PACE ranking can settle the same-codec exchange. A native PACE verdict requires a common measured peak and remains open at 7 MB. Require a gain of at least 2 points in the predeclared paired reasoning aggregate, with a confidence interval excluding zero against each eligible frozen competitor, no long-input retrieval regression, and packed throughput meeting the charter target. A rival win selects that rival. An unresolved margin retains the incumbent. Mechanism probes do not enter WIN. The 2-point threshold is a proposed practical minimum for this batch.

```searches
searches:
- {query: "recurrent-state quantization GDN Qwen scale feedback mixed precision after 2026-12-18", where: "web search and arXiv", hits: ["arXiv:2612.28739 FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding", "arXiv:2612.28848 Kwen: From Post-Trained Qwen to Fixed-State Recurrence"], open: "Both arXiv records are dated December 17. Search found no post-refresh fixed-codec head-width allocator on the target endpoint."}
- {query: "finite word length block floating point recursive filtering forced limit cycles rounding", where: "IEEE, IBM Research, MIT DSP", hits: ["Limit-cycle oscillations in digital filters", "Limit-Cycle Oscillations in Floating-Point Digital Filters"], open: "Amplitude return for a time-varying, text-forced PW-S8 map with normalized reads."}
- {query: "hybrid dynamical systems saltation matrix guards resets transversality", where: "arXiv", hits: ["arXiv:2306.06862 Saltation Matrices: The Essential Tool for Linearizing Hybrid Dynamical Systems"], open: "Discrete, simultaneous quantization switches require finite branch contrasts."}
- {query: "Kendall Shape Manifolds Procrustean Metrics and Complex Projective Spaces primary full text", where: "London Mathematical Society and full-text mirror", hits: ["Shape Manifolds, Procrustean Metrics, and Complex Projective Spaces"], open: "Scale invariance for a normalized read can fail under subsequent affine forcing."}
- {query: "Stolfi de Figueiredo affine arithmetic correlated uncertainty primary paper", where: "TEMA", hits: ["An Introduction to Affine Arithmetic"], open: "Resolution with a shared amplitude perturbation and piecewise quantizer branches."}
- {query: "Preserving Updates in Low-Bit Recurrent State Quantization; targeted sections in the GGA, PACE, STEPQuant, scale-feedback and rounding-bias papers", where: "arXiv full text", hits: ["arXiv:2610.15709", "arXiv:2610.39931", "arXiv:2610.29545", "arXiv:2609.38169", "arXiv:2610.15139", "arXiv:2611.12127", "arXiv:2611.38968"], open: "Whether finite feedback, later-write conversion, or joint guard crossings can reverse a head exchange at equal measured peak."}
refs:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931", checked: "2026-12-19"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139", checked: "2026-12-19"}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545", checked: "2026-12-19"}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169", checked: "2026-12-19"}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", url: "https://arxiv.org/html/2611.12127", checked: "2026-12-19"}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709", checked: "2026-12-19"}
- {id: "arXiv:2611.38968", title: "Quantizing the KV Cache and Recurrent State in Hybrid Language Models", url: "https://arxiv.org/abs/2611.38968", checked: "2026-12-19"}
- {id: "arXiv:2612.28739", title: "FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding", url: "https://arxiv.org/html/2612.28739", checked: "2026-12-19"}
- {id: "arXiv:2612.28848", title: "Kwen: From Post-Trained Qwen to Fixed-State Recurrence", url: "https://arxiv.org/abs/2612.28848", checked: "2026-12-19"}
- {id: "doi:10.1109/TCT.1971.1083367", title: "Limit-cycle oscillations in digital filters", url: "https://doi.org/10.1109/TCT.1971.1083367", checked: "2026-12-19"}
- {id: "Kaneko1973", title: "Limit-Cycle Oscillations in Floating-Point Digital Filters", url: "https://research.ibm.com/publications/limit-cycle-oscillations-in-floating-point-digital-filters", checked: "2026-12-19"}
- {id: "arXiv:2306.06862", title: "Saltation Matrices: The Essential Tool for Linearizing Hybrid Dynamical Systems", url: "https://arxiv.org/html/2306.06862", checked: "2026-12-19"}
- {id: "doi:10.1112/blms/16.2.81", title: "Shape Manifolds, Procrustean Metrics, and Complex Projective Spaces", url: "https://doi.org/10.1112/blms/16.2.81", checked: "2026-12-19"}
- {id: "StolfiFigueiredo2003", title: "An Introduction to Affine Arithmetic", url: "https://tema.sbmac.org.br/tema/article/download/352/291/787", checked: "2026-12-19"}
papers:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", date: "2026-10", result: "4B macro accuracy 69.83% vs 63.67% for STEP@4 with PW-S8", assumption: "Squared reference-path adjoints price individual writebacks for an additive allocation", endpoint: "Seven reasoning evaluations on Qwen3.5-4B, 5.784 vs 5.790 resident bits/value", open: "Closed-loop finite-scale effects and delayed normalized response", contradicts: ""}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", date: "2026-10", result: "Yoking dropped 0.8B INT4 excess NLL from 5.39 to 3.57", assumption: "A scale supplied by the full-precision trajectory cuts feedback while recurrent rounding continues", endpoint: "Held-out article NLL at horizon 2,048", open: "Which PW-S8 heads recover functional response at equal bytes", contradicts: ""}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", date: "2026-10", result: "MATH-500 62.6% vs 58.2% for DAMP INT4 at 6.44 bits/value", assumption: "Decay and periodic write interval price retained distortion", endpoint: "Qwen3.5-4B with thinking disabled and a 1,024-token math decode cap", open: "Native matched-peak performance in long reasoning around 4.45 bits/value", contradicts: ""}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", date: "2026-09", result: "Qwen3.8-27B 80.51 seven-task average at 4.62 resident bits/value", assumption: "Lifetime and local readout geometry summarize error sensitivity", endpoint: "Generated task scores on hybrid models", open: "Delayed conversion of aligned errors under affine writes and low-bit codec switches", contradicts: ""}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", date: "2026-11", result: "Hash stochastic rounding restored Qwen3.5-9B accuracy from 70.8% to 85.6% and reduced cap hits from 223 to 113", assumption: "Changing rounding removes bias at fixed bf16 state width", endpoint: "Free-running reasoning accuracy and cap hits", open: "Whether low-bit dynamic-scale PW-S8 has a separate allocation-relevant failure", contradicts: ""}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", date: "2026-10", result: "68–96% of nonzero update elements lost at INT4 across four model families", assumption: "Lost or reversed updates account for coherent rounding error", endpoint: "Elementwise update survival and WikiText-103 perplexity", open: "Mixed effects of successive PW departures and paired long-reasoning verdict", contradicts: ""}
- {id: "arXiv:2612.28739", title: "FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding", date: "2026-12", result: "1.70× end-to-end GDN decode speedup and 22.7% of dense recurrent-state traffic", assumption: "Online low-rank representation and value-subspace recycling are available", endpoint: "H100 batch-128, 256-step decode timing", open: "Fixed-codec, equal-byte PW-S8 head allocation in capped reasoning", contradicts: ""}
```