## Review of the draft S2 scan (four candidate gaps)

**Summary.** I checked the two closest-work citations for C-0108 myself. arXiv:2612.03029 (Local Affine Quantization for KV Caches) and arXiv:2612.04275 (Who Should Share a Scale?) both exist with the stated titles and findings. The draft is an honest scan. Its main weakness is that none of the four gaps is a search metric or a search method. The PI directive of 2026-12-04 08:15 requires at least four gaps aimed at those. Three of the four are drill-downs into our own E-0022 finding. The only candidate with real outside value, C-0108, has a numerical mechanism that is nearly certain to exist and is already documented. Its pilot (one allocation pair, 40 clusters) cannot establish a claim about allocation ranking.

My own searches add one rival. Accurate KV Cache Quantization with Outlier Tokens Tracing (arXiv:2505.10938, already in the draft's matrix as "partial") treats a few outlier tokens as contaminating the shared group statistics and handles them explicitly. That is the same mechanism as C-0108 under a different name. I also found arXiv:2605.19660 and arXiv:2602.23200 (InnerQ), which I did not open. The first result for BitDecoding-FP4 (arXiv:2611.09825) came from search snippets only. The snippets describe a single outlier channel inflating the block scale, so I did not rely on that paper. No `your_own_scan.md` was present, so there is no list comparison to make.

I did not endorse any claim status. No claim in the draft is `supported`, `refuted` or `killed`, so `endorse` is empty.

### Issues

**I1 (major). Gap type does not match the PI directive.** All four gaps ask whether a ranking is fragile under some prompt or layout edit. None is a derived metric or a search method. The draft's own `who_acts` entries are "designers would account for X", and the charter says success is a frozen benchmark-free procedure that beats both baselines.
- Counter-proposal: restate C-0108 as a metric candidate. For each layer and group size, compute the expected scale inflation of an evidence key. Use the ratio of the group range with and without the unrelated tokens in that group, taken from stored key statistics on calibration prose. Then ask whether allocation by this quantity beats grid on a layout-shifted fresh set.
- This also needs a graveyard check. G-0060 (PRISM feature-geometry bound) and the key-token objectives are close in spirit.
- Changes: it turns a "robustness question" into a candidate selector with a win row and a kill row, which the directive demands.
- Replaces: the "ranking reversal on one pair" framing.

**I2 (major). The C-0108 pilot cannot answer its own question.**
- (a) The "reversal" test uses one allocation pair, chosen as "intact, knapsack-independent". Whether a pair reverses says nothing about search-relevant ranking.
- (b) The scale effect is near-certain from the cited mechanism. The informative quantity is its size relative to the between-allocation gap. E-0023 shows that gap is only about 0.3 to 0.5 points, within noise.
- (c) The trivial rival is that coarser groups simply degrade more under any layout change. That is monotone and is not a reversal.
- (d) A 40-cluster pilot has a paired half-width well above the ±5-point threshold, and the ±5 value is hand-set.
- Counter-proposal: run a zero-GPU first step. Use the stored E-0022 and E-0023 prompts and archived key statistics to compute the fraction of evidence keys whose group range is set by other tokens, per group size.
- If that fraction is small, kill the gap without any GPU time.
- If it is large, run the GPU check on at least 3 independent allocation pairs. Preregister reversal as a sign flip of the paired gap, not a ±5 band.
- Changes: it can kill C-0108 for 0 GPU-h, or justify the GPU run.
- Replaces: the single-pair pilot and the fixed ±5 threshold.

**I3 (major). Three gaps are supporting tasks, not research gaps.** C-0110 builds on C-0106 (near-miss copies in E-0022) and C-0055. C-0111 builds on C-0107 and C-0045. C-0109 builds on C-0091 (a verdict-cache trace task). Under the stage rules, drill-downs into our own findings are `role: task` unless the answer matters outside the project. The draft's own recount is damaging here. Cap-only losses explain just 25 to 31% of the retrieval shortfall, so C-0111 is a side effect rather than a driver. The `who_acts` fields are generic ("designers would distinguish X from Y").
- Counter-proposal: mark C-0110 and C-0111 as `role: task`. Keep C-0109 as research only if it is restated as a metric: the margin between the k-th and (k+1)-th channel scores, which the draft already derives, used as a benchmark-free selection quantity. Otherwise mark it a task too.
- Rank for threads: C-0108 (restated per I1 and I2), then C-0109 (restated), then tasks.
- Changes: this decides how many threads open. Only gaps that pass the floor become research threads, and zero or one thread is an acceptable outcome.
- Replaces: the `split` of all four.

**I4 (minor).** C-0108's `closest_work` should cite arXiv:2505.10938. It names the same mechanism, so the open difference narrows to cross-allocation ordering.

**I5 (minor).** The vote's `focus` and its zero-GPU reread for C-0074 and C-0093 are fine. C-0074 has a concrete cheap check, which is decoding the frozen lookup cases to completion with a frozen parser.

```verdict
pass: false
rank: []
issues:
  - id: I1
    issue: "None of the four gaps is a search metric or search method, which the 2026-12-04 PI directive requires of the main scan. They are robustness questions about rankings, and their who_acts statements are generic."
    counter_proposal: "Restate C-0108 as a derived benchmark-free selector: the expected scale-inflation of an evidence key per layer and group size, computed from stored key statistics on calibration prose. Test whether allocating by it beats grid on a layout-shifted fresh set. Check it against G-0060 and the key-token graveyard rows first."
    severity: major
    changes: "Turns a robustness question into a candidate metric with win and kill rows, so the thread can lead to a method result."
    replaces: "The ranking-reversal-on-one-pair framing."
  - id: I2
    issue: "The C-0108 pilot cannot answer its own question. It uses one allocation pair, the scale mechanism is near-certain from arXiv:2612.03029, the between-allocation gap is only about 0.3 to 0.5 points in E-0023, and a 40-cluster pilot cannot resolve a hand-set +/-5 point band. Coarser groups degrading more is the trivial rival."
    counter_proposal: "Step 1 at 0 GPU-h: from stored E-0022 and E-0023 prompts and archived key statistics, compute the fraction of evidence keys whose group range is set by other tokens, per group size, and kill the gap if it is small. Step 2 only if it is large: at least 3 independent allocation pairs, with reversal preregistered as a sign flip of the paired gap."
    severity: major
    changes: "Can kill C-0108 for 0 GPU-h, or justify the GPU run with a decision-relevant criterion."
    replaces: "The single-pair 1-2 GPU-h pilot and the fixed +/-5 threshold."
  - id: I3
    issue: "C-0110, C-0111 and C-0109 are drill-downs into our own findings (C-0106, C-0107, C-0091) with generic who_acts. The draft's own recount shows the cap-hit explanation covers only 25-31% of the shortfall."
    counter_proposal: "Mark C-0110 and C-0111 as role task. Keep C-0109 as research only if restated as a metric (the margin between the k-th and (k+1)-th channel scores) and otherwise mark it a task. Open threads for restated C-0108 and C-0109 only; zero or one thread is acceptable."
    severity: major
    changes: "Decides which gaps become research threads (two at most) and which stay supporting tasks."
    replaces: "The split of all four gaps into threads."
  - id: I4
    issue: "arXiv:2505.10938 (Accurate KV Cache Quantization with Outlier Tokens Tracing) names the C-0108 mechanism under outlier-token terminology but is not in its closest_work."
    counter_proposal: "Add arXiv:2505.10938 to closest_work and narrow open_difference to cross-allocation ordering."
    severity: minor
  - id: I5
    issue: "The zero-GPU reread of C-0074 and C-0093 in the vote is sound."
    counter_proposal: "Keep it as written."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"KV cache quantization group scale contamination outlier token neighbors same group error evidence token retrieval mixed-precision layer allocation robustness to context layout","where":"web","purpose":"Independent check of C-0108 under outlier-token and scale-contamination terminology.","found":[{"id":"arXiv:2505.10938","title":"Accurate KV Cache Quantization with Outlier Tokens Tracing","relevance":"high","note":"Treats outlier tokens as distorting shared group statistics, which is the same mechanism as C-0108."}],"conclusion":"The mechanism is known under other names. Cross-allocation ordering under layout change was not found, but the novelty margin is narrower than the draft states."}
{"query":"https://arxiv.org/abs/2612.03029 and https://arxiv.org/abs/2612.04275","where":"arXiv","purpose":"Verify the two closest-work citations for C-0108.","found":[{"id":"arXiv:2612.03029","title":"Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error","relevance":"high","note":"Exists; shared ranges cause position-varying rounding error."},{"id":"arXiv:2612.04275","title":"Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization","relevance":"high","note":"Exists; regroups tokens that share a scale in multimodal models."}],"conclusion":"Both citations are real and match the draft's description."}
```