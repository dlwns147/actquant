```first_pass
first_pass:
- question: >-
    At the 7 MB state budget, should the allocator protect heads whose rounding
    errors survive in later KV writes, if that reverses Eq. 8's choice and recovers
    at least five percentage points of uncapped correct completions by 16,384 tokens?
  source: >-
    observations.md:2–5, E-0154 and E-0153. Live readout weighting and Eq. 8 share
    nine large-gap ordering errors; cap hits explain at least 80% of the accuracy
    gap in 312 of 319 plan pairs. Frontier state rows 1–3 and joint row 1.
  rival: >-
    GGA+PW Eq. 8 prices diagonal, single-write errors on a reference trajectory.
    Compute, Commit, Retrieve §E.3 gives a stronger directional null: after
    swapping an intermediate state, keeping only the KV it wrote over a 16- or
    64-token answer-free suffix recovered 0/120 source answers per condition.
    Its prefill edits establish that the pathway exists, but leave repeated
    low-bit writes during live reasoning open.
  test: >-
    Statistical mechanics, Mori–Zwanzig memory. Model a 16-token block by
    δs[t+1]=A[t]δs[t]+B[t]δm[t]+e_b[t], δm[t+1]=C[t]δs[t]+D[t]δm[t].
    Here s includes the recurrent state and pure-write queue, A carries the
    gated write and erase, e_b is the actual residual at head widths b, C writes
    downstream keys and values, D retains or transforms their effect, and B
    feeds later attention reads back into state. Proposition: eliminating m
    gives the delayed kernel B[t]D[t−1]…D[j+1]C[j], by substitution. After a
    state reset, a later read can still depend on e_b through m. Two equal-byte
    plans reverse the local ordering when the plan with smaller Eq. 8 cost has
    the larger projected loss of native closing-token probability through that
    kernel. Estimate finite-horizon block responses on benchmark-free free-running
    prompts; check the reduced model against exact swaps because sampling and
    packing can break the linear approximation. First use already-run discordant
    plans to bound the headroom. Then fork at the same live prefix, pulse the
    state widths for one block, and retain its new packed KV, its terminal state,
    both, or neither before sampling onward. Transfer of the completion gap with
    KV after state restoration supports pricing delayed writes; transfer with
    state alone favors the recurrent explanation. A KV-only effect below the
    replay margin leaves Eq. 8 preferred.

- question: >-
    Should the allocator keep precision on two heads jointly when their combined
    rounding errors change a later packed KV value that neither head changes
    alone, if that interaction reverses Eq. 8's equal-byte choice and recovers
    at least five points of correct completion?
  source: >-
    observations.md:2–3, E-0154. Most shared large-gap mistakes involve which
    layers retain precision, and one rounding-scale input perturbation changed
    the live cost from about 2.2 to about 4.4. Frontier state row 1 and joint row 1.
  rival: >-
    GGA Eq. 8 offers no interaction between the two head prices. The joint
    KV/state study, arXiv:2611.38968, finds weak super-additivity in its
    teacher-forced loss. It would favor the Eq. 8 exchange when the two isolated
    effects are small.
  test: >-
    Hydrodynamic stability, Pringle and Kerswell's finite-amplitude perturbation
    principle. For head-width changes i and j, calculate
    I_ij = Q(KV_ij) − Q(KV_i) − Q(KV_j) + Q(KV_0), where Q includes the actual
    K3 scale and code decisions and returns decoded values. The four KV writes
    come from the same sampled prefix, with the deployed GDN write, erase and
    read active. Proposition: in a cell with fixed metadata, if both individual
    displacements stay inside a rounding bin and their same-sign sum exits it,
    the isolated decoded changes vanish and the joint change is a code step.
    This follows directly from the bin inequalities. Variable scales require
    the full four-way pack; a step matters only if a later query can read it.
    Price the joint width choice by the change in native closing-token probability
    when transplanting just these packed entries into a common live continuation.
    Start with one early-versus-middle-layer exchange Eq. 8 orders the other way,
    using exact packed writes and a shared prefix. Compare the interaction before
    and after packing and against a same-magnitude within-bin control. A joint
    effect that survives the KV transplant and exceeds replay noise selects the
    joint price; a smooth or negligible effect favors Eq. 8. No width changes
    are made to KV.

- question: >-
    Should the allocator spend its next state bit on a head that repeatedly rounds
    back into the same code region and writes that error into later KV, if breaking
    the recurrence reverses Eq. 8's equal-byte choice and recovers at least five
    points of correct completion?
  source: >-
    observations.md:3–5, E-0154 and E-0153. Exact replay repeats bitwise, a
    rounding-sized change can double the cost, and capped traces that already
    stated the right answer carry 48% [32, 62] of the 7 MB cap gap. The text label
    does not identify the cause. Frontier state rows 1–3.
  rival: >-
    Lost in Rounding shows that unbiased rounding can remove most of a Qwen
    reasoning deficit at the same width. When Dynamic Scaling Fails shows
    that state-dependent scales can generate runaway even on fixed text.
    Those results favor bias or scale feedback. This candidate predicts a
    phase-specific persistent code error even with matched scales and comparable
    mean signed residuals.
  test: >-
    Digital signal processing, roundoff-induced limit cycles. Let F[b,j] be the
    deployed quantized GDN/PW block map during phase j of a recurring input,
    including the erase, new writes and the queue. For a period p, prove that
    cells U_j satisfying F[b,j](U_j) ⊆ U_(j+1 mod p) retain any entry in U_0
    as long as the driving blocks remain in the certified phase intervals.
    The proof is induction. The claim is conditional because sampled text
    and later KV reads change the driving blocks. Price width b by the
    benchmark-free frequency of certified residence times multiplied by the
    closing-probability deficit transmitted through KV written during residence.
    This can prefer upgrading a low-Eq. 8 head whose next width breaks cell
    closure over a high-Eq. 8 head with transient residuals. On stored generic
    continuations, check for recurring cells first. Then compare a rounding-sized
    perturbation crossing the predicted cell boundary with a same-size
    within-cell perturbation, yoke scales in both, and sample freely afterward.
    Transfer only the resulting KV writes after restoring the state. A
    phase-specific exit and a transferable recovery beyond replay noise support
    the price. An effect removed by scale yoking, or no accessible recurrent
    cells, favors the published account.
leads:
- "KV second — E-0151 p1: test whether late sampled queries preserve the observed equal-byte K3V3 advantage over odd-layer K4V2; the single-document result cannot settle the deployment trade."
```

The proposed minimum worthwhile gain is **five percentage points**, paired over items, for any locked selector. The first check is whether the already-run 7 MB plans offer that headroom over the Eq. 8 selector. For the mechanism checks, use same-shape, same-path sham forks and paired rounding-scale controls. E-0154 shows why exact repeats alone give too narrow a noise margin. The intervention checks assess assumptions of the propositions. The allocation verdict uses fresh MATH and ZebraLogic items at the 16,384-token cap, with long-input retrieval checked separately. Hold AWQ W4, K3 KV, per-head width menu, state codec, packed state bytes, measured runtime peak, and calibration allowance fixed. Compare first with Eq. 8 using the same plan search, then with the budget-matched GGA+PW rule and eligible PACE and STEPQuant recipes. The project’s GGA+PW implementation has yet to reproduce the closest published AIME/HMMT row, so the existing measurements establish headroom against the local comparator.

```searches
searches:
- query: "Gated DeltaNet recurrent-state mixed precision, KV writes, and autoregressive rounding; December 18, 2026 and newer than the frontier search cutoff"
  where: "Web search restricted to arXiv, followed by arXiv paper checks"
  hits: ["arXiv:2612.27978", "arXiv:2612.23920", "arXiv:2611.38968"]
  open: "The newest relevant hit found was December 17 hardware scheduling. The December 15 cache-swap paper directly tests suffix transfer but leaves repeated low-bit writes during open-ended decoding unresolved."
- query: "GGA Eq. 8, PACE and STEPQuant; bfloat rounding rescue; state-scale yoking"
  where: "arXiv"
  hits: ["arXiv:2610.39931", "arXiv:2610.29545", "arXiv:2609.38169", "arXiv:2611.12127", "arXiv:2610.15139"]
  open: "The strongest accounts price local error, retention, or feedback. None establishes which same-byte head plan causes harmful packed KV writes during live decoding."
- query: "Mori–Zwanzig orthogonal dynamics and memory; nonlinear minimal seeds in pipe flow; floating-point digital filter limit cycles; split coupling in stochastic chemical kinetics"
  where: "PNAS author copy, Physical Review Letters author copy, IEEE publication abstract, and SIAM author copy"
  hits: ["doi:10.1073/pnas.97.7.2968", "doi:10.1103/PhysRevLett.105.154502", "Kaneko and Mancini 1973", "doi:10.1137/110849079"]
  open: "The first three supply delayed memory, finite-amplitude reversals, and invariant-cycle conditions. Chemical kinetics supplies a fourth import for the replay check: share the minimum of the two transition masses and sample residuals separately. In decoding this can reduce paired variance while preserving each sampler's marginals. First token disagreement depends on the coupling, so the endpoint remains marginal completion."
refs:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-18"}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545v1", checked: "2026-12-18"}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169v2", checked: "2026-12-18"}
- {id: "arXiv:2612.23920", title: "Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models", url: "https://arxiv.org/html/2612.23920v1", checked: "2026-12-18"}
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/abs/2611.38968", checked: "2026-12-18"}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", url: "https://arxiv.org/html/2611.12127v1", checked: "2026-12-18"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139v1", checked: "2026-12-18"}
- {id: "arXiv:2612.27978", title: "BLoCS-GDN: Block-Level Streaming and Cooperative Scheduling for Efficient Gated DeltaNet", url: "https://arxiv.org/abs/2612.27978", checked: "2026-12-18"}
- {id: "doi:10.1073/pnas.97.7.2968", title: "Optimal prediction and the Mori–Zwanzig representation of irreversible processes", url: "https://www.ma.huji.ac.il/~razk/iWeb/My_Site/Publications_files/CHK00.pdf", checked: "2026-12-18"}
- {id: "doi:10.1103/PhysRevLett.105.154502", title: "Using Nonlinear Transient Growth to Construct the Minimal Seed for Shear Flow Turbulence", url: "https://www.damtp.cam.ac.uk/user/rrk26/Papers/PK10.pdf", checked: "2026-12-18"}
- {id: "Kaneko and Mancini 1973", title: "Limit-Cycle Oscillations in Floating-Point Digital Filters", url: "https://research.ibm.com/publications/limit-cycle-oscillations-in-floating-point-digital-filters", checked: "2026-12-18"}
- {id: "doi:10.1137/110849079", title: "An Efficient Finite Difference Method for Parameter Sensitivities of Continuous Time Markov Chains", url: "https://people.math.wisc.edu/~dfanderson/papers/AndersonCFD_SIAM.pdf", checked: "2026-12-18"}
papers:
- {id: "arXiv:2612.23920", title: "Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models", date: "2026-12", result: "KV-only retained 93.7–98.2% of complete SQuAD answers on four primary checkpoints. In the intermediate-state intervention, suffix KV recovered 0/120 source answers per condition and shifted answer margins by at most 0.005 nats in absolute value.", assumption: "Suffix tests use answer-free, controlled token blocks after an intermediate state swap.", endpoint: "Complete-answer exact match and paired answer margins following cache interventions.", open: "Whether continuously perturbed live decode writes carry enough error to reverse low-bit head allocation.", contradicts: ""}
- {id: "arXiv:2612.27978", title: "BLoCS-GDN: Block-Level Streaming and Cooperative Scheduling for Efficient Gated DeltaNet", date: "2026-12", result: "Reports up to 4.33× core and 1.80× model-level speedup against a GPU implementation.", assumption: "ASIC dataflow and cooperative scheduling for blockwise GDN variants.", endpoint: "Runtime and energy-delay product across GDN, KDA and GDN2.", open: "No same-byte state allocation or generation-quality comparison.", contradicts: ""}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", date: "2026-10", result: "Qwen3.5-4B seven-task macro 69.83% for GGA@4+PW-S8 versus 63.67% for STEP@4+PW-S8.", assumption: "Eq. 8 aggregates diagonal single-perturbation costs on a reference trajectory.", endpoint: "Generated-answer benchmark macro and output length.", open: "Repeated-write and cross-head effects at fixed head-plan bytes.", contradicts: ""}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", date: "2026-11", result: "A hash-based stochastic rounder on Qwen3.5-9B raised accuracy from 70.8% to 85.6% and reduced cap hits from 223 to 113; FP32 had 118 cap hits.", assumption: "The intervention changes bfloat state rounding at fixed nominal width.", endpoint: "Math accuracy and generation cap hits.", open: "Whether phase-specific state-to-KV transfer remains after matching bias and scales at low bit widths.", contradicts: ""}
```

The main sources for the three proposals are [GGA Eq. 8](https://arxiv.org/html/2610.39931v1), [Compute, Commit, Retrieve §E.3](https://arxiv.org/html/2612.23920v1#A5.SS3), [Mori–Zwanzig optimal prediction](https://www.ma.huji.ac.il/~razk/iWeb/My_Site/Publications_files/CHK00.pdf), [finite-amplitude transient growth](https://www.damtp.cam.ac.uk/user/rrk26/Papers/PK10.pdf), and [roundoff-induced limit cycles](https://research.ibm.com/publications/limit-cycle-oscillations-in-floating-point-digital-filters).