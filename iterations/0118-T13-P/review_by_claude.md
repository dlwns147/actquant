Gate review of the draft for thread T13, target C-0094 (what limits fixed-cost joint compression search). It proposes four candidates. I ranked them and scored their value. Two of the three issues I raised against the draft are major, and neither is fatal. The third (I3) is minor. I did not review whether the ideas will work, because the PoC answers that.

**Independent searches.**
- I searched for joint weight and KV-cache mixed-precision search with linkage-aware or dependency-aware proposals. I found only per-axis neighbours.
  - KVTuner, arXiv:2502.04420, clusters layers for KV precision search. It does not search weights.
  - KVmix, arXiv:2506.08018, scores KV layers by gradient norm.
  - TAP, arXiv:2512.07419, uses evolutionary search for mixed precision, but on DNN-style layer bit allocation, not LLM KV caches.
- None of these tests a measured causal graph as the linkage source. The dependency-guided idea is therefore not published as far as I can tell, but its closest rivals are generic "layer clustering" and "depth neighbours."
- I fetched the MixQuant page, arXiv:2607.23047. The fetch did not confirm the draft's "budget-fill control for weight-only perplexity". It mentioned only a single greedy pass and a penalty on low-bitwidth layers. Treat that citation as unverified until the control is located.

**I1 (major): the dependency-guided idea goes to a GPU search before a free replay.**
- The draft's first step is 8–12 GPU-hours with an unverified tracing cost. Its graph-quality risk is real: arXiv:2403.17806 shows circuit graphs can look right and still be unfaithful.
- The calibration archive already holds 10,520 scored rows from one 200-round search. A replay can test the same rival first, with no GPU.
  - Build joint moves from graph edges and from depth- and role-matched rewired edges.
  - Check which set better predicts the calibration-objective change across archived neighbouring rows.
- The graph is measured on benchmark-free text, so no verdict data enters.
- If edges do not beat the rewired control on the archive, the idea is killed before any search. This is the "first test against one measured rival" the stage asks for.

**I2 (major): compound byte-balanced exchanges ignore the project's own closest finding.**
- The draft does not mention C-0133 (cap proximity recovers all archived gain) or C-0132 (historical score rank beats allocation coverage). The strongest simple rival is therefore cap-fill repair with ordinary proposals.
- Make that rival the first comparison. Replay archived batches and compare the endpoints of compound moves with endpoints from ordinary proposals plus a greedy cap-fill. If endpoint sets and calibration scores coincide, kill the idea.
- The arithmetic result (one or two cache changes cannot offset a weight-bit upgrade) shows only that single swaps are infeasible. It does not show that compound moves reach better configurations.

**I3 (minor): the last two candidates are weak.**
- "Unused memory" largely restates known facts: the 5.762 GiB budget barely constrains the uniform frame (C-0078), and cap proximity recovers all archived gain (C-0133). Also, MixQuant's budget-fill control is unverified.
- "Distractor suffix capture" rests on our own E-0029 census and would only extend our diagnosis of our own artifacts. Counter-proposal: keep it as a `role: task`, and run its CPU donor-bank null only if cheap.

**Ranking.**
1. Dependency-guided placement, gated on the replay.
2. Compound byte-balanced exchanges.
3. Unused memory.
4. Distractor suffix capture.

C-0110 and C-0093 are adequately handled, as a CPU check and a zero-GPU re-audit respectively.

```searches-jsonl
{"query":"mixed-precision quantization KV cache and weights joint search LLM linkage-aware evolutionary dependency between layers allocation","where":"web","purpose":"Independent check of the dependency-guided placement idea under different terminology (layer clustering, evolutionary linkage).","found":[{"id":"arXiv:2502.04420","title":"KVTuner","relevance":"partial","note":"Layer-wise KV precision search with inter-layer clustering; no weight axis and no causal graph."},{"id":"arXiv:2506.08018","title":"KVmix","relevance":"partial","note":"Gradient-norm layer importance for per-layer KV precision."},{"id":"arXiv:2512.07419","title":"TAP","relevance":"partial","note":"Evolutionary mixed-precision search for DNN layer bit allocation, not LLM KV caches."}],"conclusion":"No work found that uses a measured causal graph to guide joint weight, KV and pruning proposals; nearest rivals are layer-clustering and depth-neighbour proposals. Titles for the three ids above are from search snippets, not fully verified (KVTuner and KVmix titles abbreviated)."}
{"query":"https://arxiv.org/abs/2607.23047","where":"arXiv","purpose":"Verify the draft's claim that MixQuant has a budget-fill control.","found":[{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","relevance":"partial","note":"The paper exists. The page fetch did not confirm a budget-fill control; it mentions a greedy single pass and a penalty on low-bitwidth layers."}],"conclusion":"The paper exists; the draft's budget-fill claim is unverified."}
```

```verdict
pass: true
rank: [dependency-guided-placement, compound-byte-balanced-exchanges, unused-memory-deficit, distractor-suffix-capture]
value: {dependency-guided-placement: 3, compound-byte-balanced-exchanges: 3, unused-memory-deficit: 2, distractor-suffix-capture: 1}
retry_ok: []
issues:
  - id: I1
    issue: "The dependency-guided idea starts with an 8-12 GPU-hour search whose graph-tracing cost is unverified, although a free replay on the 10,520-row calibration archive could test the same rival first. Circuit graphs can also be unfaithful (arXiv:2403.17806)."
    counter_proposal: "First test on CPU. Build joint moves from the measured graph edges and from depth- and role-matched rewired edges. Check which predicts the calibration-objective change across archived neighbouring rows. Kill the idea if the edges do not beat the rewired control; run a locked search only if they do."
    severity: major
    changes: "Decides whether any GPU search is run for this idea; a null replay kills it before cost."
    replaces: "The 8-12 GPU-hour first screen at 5.762 GiB is replaced by a zero-GPU archive replay."
  - id: I2
    issue: "Compound byte-balanced exchanges ignore C-0133 (cap proximity recovers all archived gain) and C-0132 (historical score rank beats allocation coverage). The strongest simple rival is ordinary proposals plus a greedy cap-fill repair, which the draft does not name. The arithmetic infeasibility of single swaps does not show that compound moves reach better configurations."
    counter_proposal: "Make ordinary proposals plus greedy cap-fill the rival. On archived batches, compare endpoint sets and calibration scores of compound moves against that rival, using the exact integer byte table. Kill the idea if the endpoints coincide or the scores do not differ."
    severity: major
    changes: "A coincidence of endpoints kills the idea at zero GPU cost; a difference licenses a matched-evaluation-count search."
    replaces: "The unnamed 'current proposal rule' baseline is replaced by cap-fill repair."
  - id: I3
    issue: "Unused memory largely restates C-0078 and C-0133, and its MixQuant budget-fill citation is unverified. Distractor suffix capture extends only our own E-0029 census, so nobody outside the project would act on it."
    counter_proposal: "Demote both to supporting tasks. Run the CPU donor-bank null for suffix capture only if cheap, and drop the unused-memory GPU run."
    severity: minor
endorse: []
```