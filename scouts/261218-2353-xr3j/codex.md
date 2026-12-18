```gaps
gaps:
- title: "A late state write can change earlier keys when a K3 block closes"
  root_question: >-
    Should a fixed-W4 hybrid allocator protect recurrent heads whose late writes change
    the packed representation of earlier keys, if doing so reverses a legal
    equal-byte Eq. 8 exchange and improves correct completion by at least five
    percentage points at the 16,384-token cap?
  contribution: >-
    A state-width cost model that accounts for the effect of shared KV scales on
    earlier keys can change which heads receive precision at fixed state and KV
    memory. A win would change how hybrid inference teams price state-width
    exchanges under chronological, shared-scale key packing.
  source_type: "bridge (our observation x a paper's account)"
  source: >-
    E-0154 p1/p2, observations.md:2–3 supplies the unexplained decision:
    live readout weighting and GGA Eq. 8 share nine large-gap ordering errors
    among equal-byte 7 MB plans. Remove it and there is no measured allocation
    failure motivating the model. E-0128 p73, line 352, localizes a measured
    +17.9 ± 2.2 percentage-point swap effect to layers 10–17 on the development
    items and shows that turning on K3 changes the measured layer prices.
    Remove it and there is no empirical basis for prioritizing early-to-middle
    layer exchanges or testing the actual K3 path first. GGA arXiv:2610.39931
    Eq. 8 sets the incumbent state price. KIVI arXiv:2402.02750 §3.3 supplies
    the transition from an uncompressed residual buffer to shared key scales.
    CATR arXiv:2612.04275 §1 establishes the effect of one token's range on the
    reconstruction of other tokens; it changes the novelty claim from discovering
    shared-scale coupling to identifying whether recurrent precision upstream
    makes it allocation-relevant during decode. Compute, Commit, Retrieve
    arXiv:2612.23920 §E.3 supplies the strongest transfer null: 0/120 donor
    answers per condition when retaining only the new KV from a 16- or
    64-token answer-free suffix. It forces a test on keys written before the
    state intervention, where the ordinary new-write pathway cannot explain a result.
  first_pass: >-
    Entry 2, repaired. The literature already establishes coupling between
    keys that share a scale. Replace the generic two-head interaction with a
    last-16/first-112 contrast at the deployed 128-token key-block boundary.
    The two donors use the same raw first 112 keys and the same token history.
  thesis: >-
    D1 / G-80 / G-81 state mixed-precision model. Frontier state row 1 is the
    allocation contest, and joint row 1 supplies the nearby short-horizon
    independent-allocation account. The tested decision is a state-width exchange
    with K3 held fixed, consistent with state-first scope.
  hypothesis: >-
    Let O be the first 112 raw keys, N_b the last 16 raw keys written with state
    plan b, and K_O(b) the decoded O slice of pack_K3(O,N_b). In a min–max
    channel with stored minimum m, stored step s and integer code c_i,
    K_i=m+s*c_i. Therefore changing the late writes can move an old decoded key
    by Δm+c_i*Δs+s'*Δc_i although its raw input is identical. Verify the
    identities against the actual stored metadata, rounding, clipping and
    rotation. Before closure the corresponding effect on O is exactly zero.
    For an attention query q expressed in codec coordinates, the change in
    log odds between old slots i and j is exactly
    q·(ΔK_i−ΔK_j)/sqrt(d). The softmax normalizer cancels. If the metadata and
    old codes agree, this effect is zero at any query. Thus an equal-byte swap
    can have a smaller Eq. 8 cost and still produce a larger change in the
    odds of reading earlier keys. Use the exact packer to evaluate whole head
    exchanges, with native model probabilities in a common post-closure
    continuation. The proposed plan objective minimizes the mean absolute
    change in probability of emitting the native reasoning-close token within
    512 further tokens when only K_O is replaced, using benchmark-free
    prompts and sampled continuations. Screen cheaply using exact old-key
    changes and fixed-query attention odds before paying for sampled forks.
    The legal disagreement is a 3→4 / 4→3 swap between same-shape heads in
    early and middle layers, keeping codec, width counts and measured bytes
    fixed. A specific swap must oppose Eq. 8 on calibration data before it
    enters the held-out contest.
  rival: >-
    The binding comparator is DP over GGA Eq. 8 with the same GGA+PW codec,
    width menu and measured bytes. Compare with the matched GGA+PW rule and
    with PACE or STEPQuant when a faithful recipe fits the same measured
    runtime budget. The strongest causal alternative is direct recurrent
    damage or a change carried only by the newly written keys and values.
    Counterexample to the original WIN: a width pulse changes only the last
    16 entries, and a transplant of the entire new block restores completion
    by six points. An equal-byte plan might also win by six points, so the
    original transplant and accuracy conditions could both pass under that
    rival. Under the repaired test, that outcome passes the whole-block
    control but fails old-key sufficiency and fails attenuation when only
    old keys are restored in the damaged donor. A broad effect produced by
    the transplant machinery also fails the identity-transplant or preclosure
    controls. For the allocator itself, a six-point gain that requires extra
    serving memory, throughput loss, or a larger build budget fails the
    matched-cost contest even if the pathway is real.
  estimand: >-
    Paired percentage-point difference in correct completion by 16,384 tokens
    between the locked shared-scale price and the strongest eligible
    equal-cost selector, on fresh Suite v1 long-output items.
  poc: >-
    Prove the reconstruction and relative-odds identities and the preclosure
    zero-effect result. First use the 21 recorded plans to bound available
    headroom over the Eq. 8 choice, solely to decide whether to fund the test.
    Then use 32 independent benchmark-free live prefixes, one closure each.
    Fork from one snapshot at slot 112 and use a common sampled 16-token
    suffix to generate both donor packs. Verify identical first-112 raw keys.
    Compare an identity transplant, old-keys-only transplant into the common
    receiver, new-KV-only transplant, and old-key restoration in the damaged
    receiver. Keep the respective receiver's recurrent state, PW queue,
    new KV and sampler fixed for the old-key edits. Implement those edits
    at the attention read so both donors retain their native shared metadata.
    Use the same read path for the shams and check the predicted preclosure
    zero. Free-run after the fork for up to 512 tokens. The specific unknown
    is whether the old-key response reverses any legal swap beyond paired
    replay noise. If it does, lock the price and the opposing picks before
    verdict data. If all eligible swaps have a practically negligible
    old-key response, retire this price for this codec and budget. A noisy
    small probe leaves the magnitude unresolved.
  win_kill: >-
    The proof and 32-prefix check qualify a candidate for the accuracy
    contest. They cannot establish an allocation win. WIN requires a
    paired 95% lower bound above +5 percentage points against the strongest
    eligible selector at equal measured peak, with the same serving
    throughput requirement and calibration/selection allowance, and the
    charter's long-input comparison passed. Adopt the new price on WIN.
    If the upper bound is below +5, retain the incumbent and retire this
    price as a route to a practically useful gain at W4/K3 and 7 MB. If
    the entire interval is below zero, the incumbent wins outright. An
    interval confined to ±5 is a practical tie; wider intervals spanning
    +5 are inconclusive. Codec-oracle mismatch, insufficient headroom, or
    an infeasible equal-cost swap is a feasibility result. The cheapest
    incumbent check is deployment-exact Eq. 8 with the same non-benchmark
    calibration and matched replay shape; if it removes the ordering
    failure, the remaining issue is local accounting or execution.
  secondary: >-
    Test old-key sufficiency and attenuation separately from the allocator
    verdict. The shared-scale explanation predicts that the post-closure
    signal appears on earlier keys under both edits, while the
    direct-new-KV account predicts no effect from either old-key edit
    beyond shams. Report the count of changed extrema and old codes,
    attention-odds changes, closing-token probability, and completion and
    cap rates. Do not infer that a five-point accuracy gain was mediated
    by KV from the allocator contest alone.
  arithmetic: >-
    Both deployed arms use Qwen3.5-4B AWQ W4, the same K3 cache and a measured
    7 MB state target. Price payload, per-group scales and zeros, residual
    buffer, state metadata and PW queue. At matched lengths verify logical
    bytes and packed peak, then verify the serving throughput requirement.
    Charge donor generation, cache snapshots, pack evaluations and free
    continuations to the challenger; give Eq. 8 the same offline budget
    and benchmark-free calibration access. The diagnostic's four arms
    cost at most 65,536 post-fork tokens at 32 prefixes × 4 × 512, plus
    donor and prefix work. Target at most 4 GPU-hours and a four-hour
    first cycle, subject to a timed smoke. The confirmatory planning target
    is 480 independent items paired across arms, with seeds clustered
    within items. The p73 development swap's 2.2-point SE at 120 items
    implies about 1.1 points at 480 only if its item-level variance carries
    over. At that precision, an observed gain above roughly 7.2 points
    would resolve WIN and one below roughly 2.8 would rule out +5.
    The p73 effect was a layer transplant, not an estimate of this method.
    Two arms at 480 items × 4 seeds have a 62.9M-token worst case at the
    generation cap. Time the actual path before setting GPU-hours for
    the confirmatory run; its fit within 64 GPU-hours is unverified.
leads:
- "Stage-1 entry 1: dropped as a standalone proposal. A whole-block transfer is compatible with ordinary changes to newly written KV, and the reduced memory kernel alone does not identify a different head exchange. The repair retained above uses identical earlier raw keys and separately edits their decoded values."
- "Stage-1 entry 3: dropped. Preserving Updates already establishes coherent loss of small writes in recurrent-only models. Token repetition and rounding sensitivity here do not establish a quantizer cycle. A periodic forced replay can create recurrence without showing that a live 7 MB plan visits it or that it survives into KV."
- "L1: dropped — forecast spread requires a calibrated relationship between the perturbation ensemble and actual model errors. The four E-0154 costs demonstrate sensitivity on one plan and text. They give no held-out link from full-precision spread to a width exchange, and spread can be weakly predictive even in idealized ensembles."
- "L2: dropped — independent alternative developed from What Attention Recalls and Recurrence Controls. A same-prefix four-arm lesion could distinguish substitutable memories from direct recurrent control: restore recurrent state, KV, both, or neither, and score continuation. A rescue by either memory can occur when both transplants independently move the next-token policy, even with no substitute copy of the same conclusion. Matching donors to a verifiable conclusion would separate those accounts, but the supplied records do not identify eligible live donor pairs or a benchmark-free way to map the result to one feasible width exchange."
- "L3: dropped — KV-width allocation is outside the state-first comparison. Repeated reads of a fixed key error can increase dependence across reads, but read count does not determine the sign of the K/V trade as queries, values and attention weights change. E-0151 is a single-document exchange."
- "L4: dropped — a minimal-cut-set allocator requires failure to persist when more heads are lowered in precision, or a tractable generalization with signed interactions. Neither premise is measured here. The surviving proposal uses a specific shared-scale operation with a counterfactual that can distinguish it from generic head interactions."
```

```searches
searches:
- query: "shared-scale cached keys, chronological block closure, and upstream state perturbations"
  where: "arXiv papers and PDF"
  hits: ["arXiv:2612.04275", "arXiv:2402.02750"]
  open: "CATR establishes cross-token scale coupling and changes token grouping in multimodal inference. KIVI establishes the residual-to-packed transition. Neither establishes a state-width reversal at fixed chronological grouping."
- query: "coherent lost recurrent updates, state/KV substitution, and role reversal"
  where: "arXiv full text"
  hits: ["arXiv:2610.15709", "arXiv:2609.04434", "arXiv:2612.21548"]
  open: "Lost-update evidence is from recurrent-only models. KV and state support different functions in fixed-model retrieval and control experiments. Retraining can reverse the roles, but does not settle the fixed-W4 width decision."
- query: "ensemble spread–skill, neural degeneracy under joint lesions, minimal cut sets, and query-weighted key error"
  where: "AMS index and abstracts, UCL author copy, NASA handbook, and arXiv"
  hits: ["Whitaker and Loughe 1998", "Price and Friston 2002", "NASA Fault Tree Handbook with Aerospace Applications", "arXiv:2612.22714"]
  open: "These accounts require an error ensemble, a functionally specific lesion, a valid failure logic, or a future-query distribution. None supplies a read-count-only sign for the K/V exchange or an eligible state allocator on these units."
refs:
- {id: "arXiv:2612.04275", title: "Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization", url: "https://arxiv.org/pdf/2612.04275", checked: "2026-12-18"}
- {id: "arXiv:2402.02750", title: "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", url: "https://arxiv.org/html/2402.02750v2", checked: "2026-12-18"}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709v1", checked: "2026-12-18"}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/html/2609.04434v1", checked: "2026-12-18"}
- {id: "arXiv:2612.21548", title: "Attention Spoils Recurrence: Reversing Memory Roles in Hybrid Language Models", url: "https://arxiv.org/html/2612.21548v1", checked: "2026-12-18"}
- {id: "Whitaker and Loughe 1998", title: "The Relationship between Ensemble Spread and Ensemble Mean Skill", url: "https://openurl.ebsco.com/contentitem/doi%3A10.1175%2F1520-0493%281998%29126%3C3292%3Atrbesa%3E2.0.co%3B2?id=ebsco%3Adoi%3A10.1175%2F1520-0493%281998%29126%3C3292%3Atrbesa%3E2.0.co%3B2", checked: "2026-12-18"}
- {id: "Price and Friston 2002", title: "Degeneracy and cognitive anatomy", url: "https://www.fil.ion.ucl.ac.uk/~karl/Degeneracy%20and%20cognitive%20anatomy.pdf", checked: "2026-12-18"}
- {id: "NASA FTA handbook", title: "Fault Tree Handbook with Aerospace Applications", url: "https://s3vi.ndc.nasa.gov/ssri-kb/static/resources/Fault%20Tree%20Handbook_NASA.pdf", checked: "2026-12-18"}
- {id: "arXiv:2612.22714", title: "Defect: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving", url: "https://arxiv.org/html/2612.22714v1", checked: "2026-12-18"}
papers:
- {id: "arXiv:2612.04275", title: "Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization", date: "2026-12", result: "Reports 14.0–24.9% fewer effective KV bits with comparable or higher average accuracy across its comparisons.", assumption: "Regrouping tokens can reduce attention-output error after Jensen correction under shared key scales.", endpoint: "Average accuracy and effective KV bits across five multimodal benchmarks and three models.", open: "Whether recurrent-state precision alters earlier keys at block closure enough to reverse an allocation with fixed chronological grouping.", contradicts: ""}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", date: "2026-10", result: "At 8K on the studied GDN, WikiText-103 perplexity was 26.85 with the proposed codec versus 79.76 for INT4 and 24.19 for FP32.", assumption: "Repeated rounding can suppress small recurrent updates; bypass and directional rounding preserve more of them.", endpoint: "Language modelling and recall on recurrent-only models.", open: "Whether the same phenomenon creates phase-dependent, KV-mediated losses under fixed-codec mixed precision in a hybrid.", contradicts: ""}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", date: "2026-09", result: "Qwen3.5-4B list indexing was 100% full, 98% KV-only and 0% recurrent-only; language following was 97%, 1% and 70%, respectively.", assumption: "Selective memory retention after a split prefill identifies functional contributions in the tested tasks.", endpoint: "Recall and control behavior after cache interventions.", open: "Whether the memories substitute for one another in live low-bit reasoning at fixed state bytes.", contradicts: ""}
```

The supplied evidence does not verify a naturally occurring width exchange that reverses Eq. 8 through earlier packed keys, or confirmatory runtime within the 64 GPU-hour cap. The packed implementation’s metadata arithmetic still needs the proposed check. The weather comparison was verified at the abstract level. The closest published boundary for the surviving proposal is the established effect of token membership on shared key scales, combined with KIVI’s flush of buffered keys at the block boundary. [CATR](https://arxiv.org/pdf/2612.04275) · [KIVI §3.3](https://arxiv.org/html/2402.02750v2#S3.SS3)