```gaps
gaps:
- title: "Price the loss of later writes caused by radial state inflation"
  root_question: "At 7 MB with PW-S8, can pricing the response lost to later writes reverse an equal-byte head-width exchange and improve capped reasoning accuracy by at least 3 percentage points over the strongest eligible allocator?"
  contribution: "A per-head price for the effect of state inflation on later writes improves mixed-precision allocation at fixed codec and measured peak memory. A win would change which heads practitioners protect when immediate normalized readout error favors a different allocation."
  source_type: "bridge"
  source: >-
    Observations lines 2 and 4, E-0142 p1, and qphJ K1 as reported in areas.md supply the motivating
    combination: a persistent 2-bit norm outlier, cancellation at the immediate RMS-normalized
    read, and the failed price for immediate radial error. Without these, there is no measured
    reason to target delayed conversion or revisit K1. E-0138 and E-0153 establish the 7 MB Eq. 8
    incumbent and its cap-related deficit. Without them, measure the deficit before an allocation
    contest. arXiv:2610.39931 Eq. 8 and §4.3.2, arXiv:2610.29545 §5.3, and
    arXiv:2609.38169 Prop. 1 define the three frontier rivals and the read-before-merge map.
    Without these, the matched comparison and the time at which each write enters the read are
    unspecified. Shoval et al. (2010), Supporting Information Eq. S4, supplies the co-scaling
    control: transform the initial condition and future input together. Removing it leaves the
    state-only pulse from stage 1, which can mistake a change in subsequent quantization for
    conversion by later writes.
  first_pass: >-
    Stage 1 entry 2 and lead L1. The stage-two map sharpened the alternative from generic
    readout error to persistent running-state rounding. StateTier Table 1 found a large
    BFloat16 running-state penalty even though an INT8 resting checkpoint was nearly
    harmless. The repaired design uses a finite state-only intervention and a state-plus-writes
    control, then tests an actual packed allocation. New since qphJ K1 is the explicit
    co-scaling intervention and a price of its broken symmetry by later writes. The 29.9-point
    reconstruction-plus-precision result remains a bundled observation.
  thesis: "G-80, recurrent-state frontier rows 1–3. Build a benchmark-free head-width price for delayed conversion in finite PW-S8."
  hypothesis: >-
    Import fold-change invariance from sensory systems. On one head, replay the deployed PW-S8
    map O_t=Q_b(A_t O_{t-1}+E_t), where A applies decay and erase, E is the transformed
    departure from the eight-pair queue, and Q_b refits and stores the actual group scale and
    b-bit codes. At a snapshot take the represented full state S_b, including its live queue,
    and the same-input FP32 reference S_*. Estimate the positive aligned inflation
    g_b=max(1,<S_b,S_*>/||S_*||²). This candidate targets inflation. It leaves deflation
    unpriced. At a later read, let x=qᵀΦ(S_b/g_b) and z=qᵀΣΦW, with Φ composed from captured
    erase and decay and W the intervening writes, timed at their actual PW reads. Let F be the
    captured gate and output projection applied to the exact RMS-normalized read. Set
    u=F(x+z)-F(x), and price the width by
    C_h(b)=mean clip_[0,1](1-<u,F(g_b x+z)-F(g_b x)>/||u||²).
    Give zero weight to probes whose clean response is below a fixed numerical resolution
    floor. Every input comes from benchmark-free captures. The predicted loss is a fraction
    of the response to the same later writes, measured along that response.

    The law follows from linear propagation of the snapshot and the new writes separately.
    With exact positive homogeneity and zero RMS epsilon, scaling both by g leaves the
    normalized read unchanged. Scaling the snapshot alone changes the relative write amplitude
    by 1/g. The assumptions that can break in PW-S8 are positive homogeneity after metadata
    and queue rounding, common downstream rounding, and common gates in free generation.
    Check the first two on exact codec replays with captured inputs. The packed contest
    addresses the third. A finite check also covers large g, for which the stage-one derivative
    is inadequate.

    Begin with the 7 MB incumbent plan. Promote a 2-bit head to 3 bits and demote a same-layout
    3-bit donor to 2 bits. The recorded layer-29 outlier is the first recipient to screen.
    Require the lower bound on the recipient's promotion gain minus the donor's to be positive
    while Eq. 8 and frozen C_w prefer the original widths. Use the same prespecified rule
    across all 768 heads and at most one exchange in the first packed contest. The width
    inventory, pivots, queue and packed allocation class determine the bytes. The score
    has no runtime state.

    When the whole live error comes from inflation, is parallel to u, and all probes have
    the same response norm and weight, live squared readout error is proportional to the
    squared response-loss fraction. In that case the prices may order widths identically.
    Outside that case they can disagree. For example, one head can lose a component of a
    later write through inflation while another has the same total readout error from an
    angular defect at g=1. C_h prices the first loss and assigns zero to the second.
  rival: >-
    At 7 MB the strongest measured same-codec incumbent is Eq. 8 head DP. Compare the
    published GGA+PW rule too, and include frozen C_w and the prior stored P69HG7 plan as
    stronger local checks. The cheapest existing action is to keep whichever of these
    frozen plans wins on the fresh units. For the published retention accounts, test STEP
    with PW and assess PACE's published head order separately from the native PACE codec.
    A transplanted PACE order can contest the selector on shared PW-S8 bytes. It cannot
    establish a win over native PACE. A native comparison requires a common measured
    peak and faithful recipes.

    The concrete counterexample is that the challenger repairs the response on the captured
    head, rescues 40 of 500 incumbent failures, and breaks 40 incumbent successes. It uses
    the same peak and passes the throughput test. A mechanism-based WIN would deploy a
    plan with zero net gain. Under the repaired rule the paired accuracy lower bound cannot
    exceed 3 points, so the incumbent stays. In a second case the challenger gains 4 points
    with a 3.2-point lower bound but costs more to calibrate or execute under the agreed
    cost comparison. The accuracy clause passes and the resource clause blocks WIN.
  estimand: "The paired change in the prespecified, equally weighted MATH and ZebraLogic capped-accuracy aggregate for the frozen exchange versus each eligible frozen comparator."
  poc: >-
    First check the missing feasibility fact: a same-layout donor exists whose exchange is
    ordered in opposite directions by C_h and both Eq. 8 and frozen C_w, at a resolvable
    margin. Query the stored width table, then use eight independent non-benchmark late
    chunks for a pilot on the recorded outlier and legal donors. Cap the pilot at 2 GPU-h,
    about one hour on two GPUs. If the price agrees with the existing selectors or the
    packed byte ledger rules out the exchange, stop the 7 MB candidate. This is an
    allocation feasibility result. Confirm a discovered pair on 24 separate captured
    traces before any benchmark verdict. The proof obligation is the co-scaling identity
    for the captured affine recurrence and its finite-codec discrepancy bound. Measure
    the scale and queue rounding discrepancies to check that bound.

    Freeze the widths, then use a target of 250 fresh MATH and 250 fresh ZebraLogic items
    with one common seed per item and a 16,384-token cap. Score final correctness with the
    existing evaluators. Compare on identical prompts and weights, fixed K3, the real
    packed cache path, and identical generation limits. Check the release or stated
    recipe deviations against the closest reproducible published row before accepting
    published controls. Report individual task results, cap hits, long-input retrieval
    and the packed memory and throughput measurements. The 500 fresh eligible items
    and their discordance rate are planning inputs that still need confirmation.
  win_kill: >-
    WIN requires that the lower paired 95% bound exceeds +3 points against every eligible
    frozen comparator, with matched measured peak memory, no long-input retrieval regression,
    the charter's packed throughput target, and measured build and selection costs no higher
    under the same calibration allowance. Three points is a proposed practical margin,
    roughly half the observed 6.8-point development headroom from a different plan.
    Deploy the frozen exchange on WIN. If a valid comparison puts the upper bound below
    +3 points versus the strongest comparator, retire this price for a one-exchange
    decision at the tested 7 MB operating point. If the interval lies within ±3 points,
    call a practical tie and choose the cheaper recipe, retaining the incumbent at equal
    cost. An interval crossing the decision margin is inconclusive. An unreproduced baseline,
    missing feasible exchange, or missing common native PACE point is a feasibility result.
    Any win at 7 MB is limited to the comparators that fit there.
  secondary: >-
    Compare the same head, width and inputs on three paths: neutralized snapshot with
    original future writes, original inflated snapshot with original future writes, and
    inflated snapshot with co-scaled future writes. Scale the snapshot's live queue
    along with its old state, retaining queue ages. Hold keys, erase, decay and queries
    fixed. Replay exact scale refits and queue metadata on every path. The symmetry
    predicts that co-scaling restores the neutralized normalized response up to epsilon
    and finite rounding, while state-only inflation attenuates the transverse write
    response. Use the immediate read to measure the epsilon and snapshot re-encoding
    effects. Bound the codec discrepancy by propagating the measured armwise residual
    differences through the captured A operators to each read. If that bound covers the
    contrast, the mechanism remains unresolved. A large norm correction without a
    response rescue is consistent with the residual-loss account of arXiv:2610.15139.
    The diagnostics never determine a contest WIN.
  arithmetic: >-
    A 2→3 and 3→2 exchange of identically packed heads changes zero payload bits in total.
    Check scale and queue side information, alignment, scratch and the measured runtime peak
    for every arm. One width-table pass over 24 windows × 256 tokens × 768 heads × 5 widths
    is 23.6 million head-steps. At a measured 1,000 head-steps/s that is 6.6 GPU-h per pass.
    Budget 32 GPU-h for capture, the price table and the pair checks, 14 for comparator
    reproduction and calibration, and 16 for the packed verdict and retrieval, plus the
    2 GPU-h pilot. These are ceilings, not timings. At four equally utilized GPUs the full
    ceiling is about 16 GPU-hours of wall time on the critical path if the work parallelizes
    across all four, before setup and queue delays. Meter each recipe separately, including
    the new capture, replay and selection. A packed verdict arm generates at most 8.19 million
    tokens for 500 items, or 0.38 GPU-h at 6,000 aggregate tokens/s before prefill and
    tail utilization losses.

    A single locked calibration contrast has per-trace range [-2,2]. With 24 independent
    traces, its distribution-free 95% Hoeffding half-width is about 1.11 price units.
    Also report the paired trace interval and the codec discrepancy on the same scale.
    Require their combined uncertainty to be smaller than the proposed exchange margin.
    On 500 independent verdict items, 10% paired discordance gives an approximate 95%
    half-width of 2.8 points, and 20% gives 3.9 points. To clear a +3-point lower bound
    would then require an observed gain of about 5.8 or 6.9 points, respectively. Compute
    actual intervals from the paired outcomes. The 29.9-point E-0142 result came from
    changing reconstruction and later precision together on unfinished reasoning traces.
    The 6.8-point E-0154 result compares whole development plans. Neither is an effect
    estimate for the proposed exchange.
```

**Leads**

- **L1 — developed in the gap.** The new contrast is co-scaling the captured future writes while preserving their timing. The width decision requires an actual reversal against both Eq. 8 and \(C_w\).
- **L2 and stage 1 entry 1 — dropped.** A bounded-norm threshold can fire on the known scale-feedback failure while later normalized write response remains damaged. I considered branching two scale trajectories from the same starting code and removing subsequent writes to isolate amplitude return. That identifies persistence on captured forcing, but gives no head price when the norm rescue leaves functional response unchanged. The supplied 7 MB records contain no isolated functional effect for the outlier, and drr1 already found valid finite-code margins that moved no width. [When Dynamic Scaling Fails](https://arxiv.org/html/2610.15139)
- **Stage 1 entry 3 — dropped.** Two aligned sub-grid writes can jointly cross a rounding boundary under the existing coherent lost-write account. The four-arm contrast can remain nonzero with yoked scales and vanish with fixed codes, exactly as proposed, while ordinary write accumulation explains the result. I considered reversing write order while holding their transported sum fixed. Delta erase and intermediate reads change the contributions of the two orders. Once the existing lost-write account is evaluated on those same transitions, the reversal supplies no exclusive prediction or supported width exchange. [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/html/2610.15709)
- **Independent stage-two alternative — dropped.** The query-addressing paper suggests pricing heads by changes in a downstream attention reader’s top-two address margin. A query-only transplant paired with a fixed-KV control could distinguish query movement from changes to stored keys. The measured effect is on controlled dictionary retrieval. The batch has no measured address failure on the capped reasoning units and no established benchmark-free way to identify which address should be preserved there. This would move the batch outside its later-write and scale-feedback comparison. [Who Asks, Who Answers](https://arxiv.org/html/2611.01909)

```searches
searches:
- {query: "state and input co-scaling, fold-change detection, exact transient invariance", where: "PNAS full text and Caltech repository", hits: ["doi:10.1073/pnas.1002352107 Fold-change detection and scalar symmetry of sensory input fields"], open: "Whether finite scale metadata and queue rounding preserve the co-scaling identity on PW-S8."}
- {query: "targeted check of the running-state versus checkpoint contrast cited by the stage-two map", where: "arXiv full text, Table 1", hits: ["arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"], open: "The exact active state requires a full-precision slot. The paper leaves low-budget active head allocation open."}
- {query: "targeted check of the state-to-query transplant cited by the stage-two map", where: "arXiv full text, §§4–5", hits: ["arXiv:2611.01909 Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models"], open: "No measured query-address deficit under the target low-bit state plan and capped reasoning endpoint."}
refs:
- {id: "doi:10.1073/pnas.1002352107", title: "Fold-change detection and scalar symmetry of sensory input fields", url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC2936624/", checked: "2026-12-19"}
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603", checked: "2026-12-19"}
- {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909", checked: "2026-12-19"}
papers:
- {id: "doi:10.1073/pnas.1002352107", title: "Fold-change detection and scalar symmetry of sensory input fields", date: "2010-09", result: "The response trajectory is invariant to common positive scaling of the input and its adapted starting condition under the paper's symmetry conditions", assumption: "The state transformation is equivariant with the input transformation and preserves the output", endpoint: "Transient sensory response and spatial search", open: "Finite discrete codec resets, scale metadata and normalized reads are outside the model", contradicts: ""}
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", date: "2026-12", result: "Qwen3.5-9B zero-shot MATH-500 FP32 67.5%; INT8 resting and FP32 running state −0.6 ±0.9 points; BF16 running state −11.1 ±1.2 points, paired standard errors", assumption: "An active sequence gets a full-precision state slot", endpoint: "Paired final accuracy over 500 items and serving throughput", open: "Fixed 7 MB active state and per-head low-bit allocation", contradicts: ""}
- {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", date: "2026-11", result: "Address output transplants redirected 97–99% of Qwen3.5-9B dictionary lookups across formats; the reported recurrent-state transplant redirected 99%", assumption: "Matched donor and host questions with the same dictionary identify the address circuit", endpoint: "Controlled retrieval, attention target and final answer", open: "Whether near-tied addresses explain capped reasoning failures under the deployed state codec", contradicts: ""}
```

I could not verify a packed donor exchange, its separation from \(C_w\), calibration timing, the fresh-item discordance rate, or faithful native PACE at the 7 MB peak. The stored-data exchange check is the first decision point.