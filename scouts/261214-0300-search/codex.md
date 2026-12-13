```gaps
gaps:
- title: "Can earlier recurrent-state compression change which memory to protect next?"
  root_question: >-
    As output grows under a hard memory cap, can KV written by a previously
    compressed recurrent state reverse the next equal-cost KV versus state
    decision even when the current tokens, running state, and cache formats match?
  contribution: >-
    If the prediction holds, hybrid decode searches need to preserve how affected
    KV pages were produced when merging paths that reach the same length, memory
    use, and precision settings. The result would identify when a search keyed
    only by those settings discards a better continuation.
  source_type: "bridge (our observation x a paper's account)"
  source: >-
    E-0111, observations line 7, supplies the tested operating point and the
    closest retired method. At 144.83 MB, PK scored 60.3%, LS 60.7%, and their
    combined schedule 55.3% (−5.0 pp versus PK, 95% CI −7.1 to −2.8).
    Without it there is no measured deficit for the combined schedule.
    E-0070 and E-0082, lines 95 and 98, define the boundary to challenge.
    A released state error had a KV-carried loss tail on prose, while the
    tail was near zero at GGA's own widths. Without these results the study
    would neither have a candidate carrier nor a reason to require the actual
    deployed codec and a free-generation decision.
    StateTier, arXiv:2612.07603 §§3.1 and 5.2, supplies the strongest
    competing explanation, repeated rounding of the live state. Without it
    there is less reason to equalize the live state at the fork.
    HybridQuant, arXiv:2611.38968 §§4.4 and 8, hybrid frontier row 1,
    supplies the practical rival of protecting state and shrinking KV first.
    GGA+PW and PM-KVQ, hybrid row 2 and dense row 5, define the continuation
    recipes. Without those rows the test could reverse two weak choices and
    leave the practical allocation decision untouched.
  first_pass: >-
    Repairs the stage-1 compression-order question. Two intact histories can
    reverse the ranking simply because they arrive with different live
    recurrent states. The second source's StateTier entry makes that
    counterexample especially credible. The repair copies only the tested KV
    rows onto a common fork and includes an identical-history copy control.
    The new contrast after E-0082 is whether rows written under the existing
    GGA+PW switch change a later allocation decision in free generation.
  thesis: "D1 and D-095, jointly searching KV and recurrent-state schedules across memory caps as output grows"
  hypothesis: >-
    Repeated GDN compression can alter the keys and values written during a
    decode window. Returning to a common, clean running state leaves those
    rows in the cache. With rows from FP32-state replay, continuing with FP32
    state and demoting KV should win. With rows from GGA+PW-state replay,
    retaining more KV precision and demoting state should win. Each advantage
    must exceed 6 pp to imply at least 3 pp value from knowing the history
    when the two controlled histories are equally frequent. These are
    proposed decision margins, with no measured crossover at either cap.
  rival: >-
    The practical rival is PK's progressive KV with FP32 running state,
    alongside the published StateTier and HybridQuant accounts. After restoring
    identical active state and holding token IDs and KV encoding fixed, this
    account allows overall accuracy to change but predicts no useful reversal
    of the two continuation choices. Concrete counterexample on the same items
    at 144.83 and 150 MB: the state-protecting versus KV-protecting arms score
    66% versus 58% with FP32-produced rows and 60% versus 52% with
    GGA+PW-produced rows. Both caps and all cost checks can pass, identical-copy
    controls can pass, and the pooled six-point damage can be precise. The
    signed continuation advantages are +8 and −8 pp, so the required
    crossover fails at both caps. A second counterexample is a crossover
    caused by different KV grouping or a bad cache copy. Matching group
    membership, write formats and conversion counts, plus the identical-copy
    control, makes that outcome a failed feasibility check.
  estimand: >-
    At each cap, half the smaller of two signed paired accuracy contrasts:
    the advantage of protecting state on FP32-produced rows and the advantage
    of protecting KV on GGA+PW-produced rows. A positive value measures how
    much the predicted history-dependent choice gains over the better fixed
    continuation in the balanced intervention.
  poc: >-
    Start at the measured 144.83 MB per-sequence reservation. On one
    non-verdict item, verify that the runner can interchange the same-position
    KV rows with identical packing and that both continuation choices
    fit through 16,384 output tokens at matched cost. Use a fixed decode
    window before the fork, chosen from reservation accounting. Replay the
    same generated prefix with FP32 and with the existing late GGA+PW switch,
    using the same KV write formats and grouping. At the fork use the same
    FP32 GDN and convolution state, tokens, sampler state, and all KV rows
    outside the window. Cross the two donors with two forward choices:
    protect the running state and reduce KV widths, or hold more KV precision
    and spend the same bytes on the existing GGA+PW state. Add an
    identical-history copy control and unmodified PK/LS anchors. The cheapest
    control is the identical-history round trip. If it changes the logits
    beyond codec tolerance or changes scored outputs systematically, fix
    replay and rerun the smoke check. If the byte ledger and packed smoke
    cannot furnish both choices, the comparison is infeasible at that cap.

    Target 600 distinct held-out MATH problem clusters, paired across arms.
    Eligibility is fixed from an unbudgeted W4 reference reaching the fork,
    before seeing branch outcomes. Use finalize87, with 16K-capped answers
    scored zero. Record how many items were screened out and make the claim
    only for requests reaching the fork. Repeat the locked comparison at
    150 MB after the first result warrants extending the test. No deficit is
    assumed at 150 MB. ZebraLogic is a separately scored transfer check.
    The target fresh count, packed fork support, and packed replay speed
    still need verification. Budget about 7–10 GPU-h per cap and target
    less than four hours submission-to-score with independent arms on the
    same GPU type.
  win_kill: >-
    WIN at a cap requires the simultaneous 95% lower bounds for both signed
    paired contrasts to exceed +6 pp after the eligibility, replay and cost
    checks pass. A WIN at 144.83 MB warrants the locked 150 MB replication.
    A WIN at both caps warrants retaining KV write history in a search over
    joint trajectories. KILL at a cap requires the simultaneous upper bound
    on either signed contrast to be below +6 pp. A valid KILL at both caps
    retires tracking this particular history for these continuation choices
    and keeps the strongest measured budget-and-length schedule. If the same
    continuation wins in both histories, that choice carries forward at the
    tested cap. Intervals spanning the decision margin are inconclusive.
    A failed smoke check or insufficient eligible items is a feasibility
    outcome. A later allocator would still need a fresh matched-cost contest
    against PK, LS, and the best eligible static and published recipes.
  secondary: >-
    Report generated tokens, correct finishes, wrong finishes and open
    thinking at 16K by cap and task. Read the next-token logits immediately
    after the fork and on a short common continuation. These reads can show
    whether a measurable logit difference persists, but cannot pass the
    accuracy rule. An identical-copy effect indicates an implementation
    problem. A donor effect with an unchanged choice is compatible with an
    accuracy effect that does not require changing the search. Any later
    method contest also checks HELMET 16/32/64K and RULER-hard separately.
  arithmetic: >-
    The W4 model, batch, and hardware are fixed. At each cap, verify no
    overflow at any step and compare physical peaks within 1%, counting
    KV payload, scales and offsets, residual window, GDN and convolution
    state, PW queue, and conversion scratch. Match continuation cost on
    fixed-length replay, including transition work and per-token latency.
    Keep total free-run latency visible because the generated length is an
    outcome. Charge donor construction, copies, and all scoring to the PoC.
    A deployable method would separately bear its own calibration, search,
    selection, metadata and any replay costs.

    At E-0111's measured fake-quant rate of approximately 3,500 generated
    tokens/s, 600 full 16,384-token outputs are about 0.78 GPU-h per
    scored arm. Four crossed arms, controls, native anchors, donor replay,
    and packed calibration give the 7–10 GPU-h per-cap estimate. This is a
    planning estimate using E-0111's runner rate, not measured packed-fork
    throughput. With 600 independent problem clusters and 15% within-pair
    discordance as a planning assumption, the paired SE is about 1.6 pp,
    or roughly ±3.6 pp with two simultaneous one-sided bounds at one cap.
    This can exclude a 6 pp conditional advantage near zero, or certify
    a clear advantage near 10 pp in both histories; effects near 6 pp
    can remain unresolved. Use problem-cluster intervals with observed
    discordance. E-0111's −5.0 pp was the effect of the complete combined
    schedule on its 8–16K MATH cohort, and supplies no interaction effect
    size for this intervention.
```

```leads
leads:
  L1: >-
    dropped - E-0117 measures a one-head change on fixed tokens, while E-0100
    changes the whole running state in free generation. The contrast does
    not isolate horizon. The independent alternative from LORE-KV was to
    compare short and branched lookahead on the same joint actions. LORE-KV
    already establishes the lookahead principle for KV eviction, and the
    existing E-0111 schedule pool shows no positive oracle advantage over
    PK. A longer surrogate has no demonstrated held-out decision to improve
    within that pool.
  L2: >-
    dropped - A cap-by-length lookup table changes the representation of the
    search. It supplies neither a distinct allocation principle nor a
    feasible equal-cost decision where it predicts an advantage over tuned
    PK and LS. The candidate above tests whether such a table can safely
    merge histories in the first place.
  L3: >-
    dropped - FP32 protection is already motivated by StateTier and
    head-selective protection by GGA and STEPQuant. E-0109 varies compressed
    GGA+PW widths and E-0100 compares full-state formats. Neither measures
    answer recovery when bytes are moved from KV to exact running heads.
    Intermediate storage points alone establish a larger menu.
```

```searches
searches:
- query: "StateTier running-state versus checkpoint compression, matched reasoning controls"
  where: "arXiv v2, §§3.1 and 5.2"
  hits: ["arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"]
  open: "The within-model control establishes the live-state rival. It leaves open whether affected KV changes the next same-cap allocation."
- query: "Qwen3.5 fixed generated prefix KV patching and continuation"
  where: "arXiv, abstract and inference appendix"
  hits: ["arXiv:2610.41480 KV-Cache Patching: Tracing How and Where Fine-Tuned Behaviors Arise"]
  open: "The intervention transfers some fine-tuned behaviors through KV with reasoning disabled. It leaves open a same-weight, same-prefix hybrid precision-allocation decision."
- query: "LORE-KV cost-matched lookahead controls and evaluation"
  where: "arXiv v2, §§4 and 5"
  hits: ["arXiv:2610.07643 Monte Carlo Estimation for KV Cache Eviction"]
  open: "The gains concern eviction scored from future queries. The paper does not validate a joint running-state and KV ranking across decode caps."
refs:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v2", checked: "2026-12-14"}
- {id: "arXiv:2610.41480", title: "KV-Cache Patching: Tracing How and Where Fine-Tuned Behaviors Arise", url: "https://arxiv.org/abs/2610.41480", checked: "2026-12-14"}
- {id: "arXiv:2610.07643", title: "Monte Carlo Estimation for KV Cache Eviction", url: "https://arxiv.org/html/2610.07643v2", checked: "2026-12-14"}
papers:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", date: "2026-12", result: "On Qwen3.5-9B MATH-500, BF16 running state lost 11.1 points in zero-shot generation. INT8 resting checkpoints with FP32 running state changed accuracy by +0.2 points in the restore-heavy condition.", assumption: "A resting copy is rounded once, while the running copy is rewritten every token.", endpoint: "Paired MATH-500 accuracy and hybrid serving throughput.", open: "Whether previously written KV preserves a consequential effect after the running state is equalized.", contradicts: ""}
- {id: "arXiv:2610.41480", title: "KV-Cache Patching: Tracing How and Where Fine-Tuned Behaviors Arise", date: "2026-10", result: "Patching LoRA-produced KV into the base model transferred some language and alignment behaviors. Effects grew with the amount patched and concentrated at a few positions.", assumption: "Same-position KV can be interchanged across a base model and its LoRA variant.", endpoint: "One-turn generated behavior, including Qwen3.5-4B with reasoning disabled.", open: "Same-weight precision interventions and the ranking of future memory decisions.", contradicts: ""}
- {id: "arXiv:2610.07643", title: "Monte Carlo Estimation for KV Cache Eviction", date: "2026-10", result: "At 128 retained entries, LongBench on Qwen2.5-14B rose from 45.49 to 48.24. Per-sample elapsed time was 1.46–2.77× AnDPro across tested backbones.", assumption: "Sampled continuations supply useful future queries for ranking KV entries.", endpoint: "LongBench and RULER at fixed eviction budgets, plus per-sample overhead.", open: "Whether future queries improve joint recurrent-state and KV allocation at matched runtime cost.", contradicts: ""}
```

The supplied records do not establish the fresh eligible count, support for the packed-engine fork, or the matched continuation pair at 150 MB. The proposed 3 pp margin applies to the balanced diagnostic intervention. Its value in deployment depends on how often each history occurs.