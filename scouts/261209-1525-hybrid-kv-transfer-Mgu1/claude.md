```gaps
gaps:
- title: "Does a hybrid's upstream error last as long as the attention KV entries it corrupts, rather than for its own recurrent decay?"
  root_question: "In GDN + softmax-attention hybrids, does a quantization error in an early recurrent layer (its state or its weights) do lasting damage by corrupting the K/V that the few attention layers store for every later token, so that its effective lifetime is the KV entry's lifetime and not the layer's decay half-life?"
  contribution: "If the hypothesis wins: 'State- and weight-precision sensitivity in hybrid LLMs is set by how much downstream attention reads the layer's output, not by its own decay. Cutting only the attention KV path removes most of the layer-0 damage, and the damage persists long after the recurrent error has decayed.' Authors of decay- or lifetime-based state allocators (DAMP, PACE, the Gramian method, LoReS, STEPQuant) would have to replace or extend their retention term with a downstream-KV exposure term. Hybrid W/KV/state allocation would become joint through that path instead of per-component."
  source_type: "bridge (our observation x a paper's account) + lit-lit"
  source: >-
    (1) arXiv:2611.38968, layer sweep. Storing only layer 0's state at 4 bits accounts for 38% (0.8B) / 80% (4B) of the summed single-layer damage. Half-life does not predict sensitivity (Spearman -0.08 / +0.13), and layer 0 has one of the shortest half-lives. The authors' explanation ('written from raw token embeddings and read by every layer above it', i.e. position in the network) is stated, not tested. Removing this source removes the phenomenon and one of the two rivals; the gap would shrink to E-0058 alone.
    (2) arXiv:2609.30950 (observability-Gramian distortion weights) and arXiv:2610.29545 PACE ('keeps the heads that retain rounding error longest at eight bits'; the map lists as open 'whether the heads that retain error longest are the ones that determine exact record identity'). These are the decay-lifetime rival and the strongest allocators at matched memory. Removing them leaves no published rule for the result to overturn and no matched-byte comparator for the derived score.
    (3) arXiv:2609.04098: the delta-rule recurrence keeps injected noise at a plateau and forgets a state impulse within hundreds of steps. This fixes the within-recurrence lifetime the rival predicts. Without it, the 'damage persists after release' prediction has no published contrast.
    (4) Our E-0058 (Qwen3.5-2B, W4 + K2V4 lookup, 32K): under K8 the stored-K error drops 0.395 -> 0.291 while the attention-input key error stays at 0.30, and BF16 GDN key-producer rows rescue 11 of 19 wrong records. Upstream error therefore sits in what the attention layers store, and quantizing the cache does not remove it. Removing this observation leaves the KV-path hypothesis without empirical motivation.
    (5) Our E-0059: W3 retrieval gap recovered 0.86 / 0.58 by Fisher-chosen rows in layers 0-3, mostly layer-0 GDN out_proj. Removing it drops the weight arm of the test (state only).
    Dropped as decoration: arXiv:2610.15139 (first-three-layers concentration, a corroboration that changes nothing in the test), DAMP / LoReS / STEPQuant (same rival family as source 2), GateSight arXiv:2610.14754 (shows recurrent signals predict KV utility, not error transport).
  first_pass: "Stage-1 entry 1. The literature map confirms the route is open: line 110 'leaves open how faithfully those layers encode inputs from quantized upstream layers'; line 102 'leaves open whether perturbing a recurrent write changes the factual content carried by those entries'. It also adds PACE as the strongest matched-memory comparator. Our E-0057 (4-bit state writeback during ingestion causes format collapse or drift, not wrong records) and E-0047 (state errors rarely produce wrong records) narrow the scope: state is tested decode-only and the primary endpoint is NLL, with record identity as an endpoint only for the weight arm."
  thesis: "T-4 (hybrid W/KV/state quantization): an allocation score built from the path an error takes, replacing decay-lifetime scores."
  hypothesis: >-
    Damage from a layer-l GDN error = (error at the layer output) x (exposure of downstream attention K/V to that output) x (number of later queries that read the corrupted entries). The recurrent decay only sets how many tokens get corrupted while the error is live. Quantitative predictions for layer-0 state at 4 bits, decode-only, Qwen3.5-2B:
    (a) Recomputing every downstream attention layer's K/V from the FP residual (KV path cut) removes >= 50% of the teacher-forced NLL damage.
    (b) In a quantize-then-release arm (state quantized for steps t0-T/2, FP afterwards), the excess NLL at more than 20 half-lives after release is still >= 50% of the excess just before release, because the corrupted KV entries stay in the cache.
    (c) Across the 18 GDN layers, sensitivity per unit of injected output error rank-correlates (rho > 0.6) with the KV-exposure Jacobian and not with half-life.
  rival: >-
    Decay-lifetime account (arXiv:2609.30950, PACE; plus arXiv:2609.04098's impulse forgetting): damage lives inside the recurrence, so (a) the KV cut changes damage by < 20%, and (b) after release the excess NLL falls to ~0 within a few half-lives (layer-0 half-lives are about 1-14 tokens).
    Position / residual-amplification account (arXiv:2611.38968): damage reaches the output through the residual stream and every downstream layer, so (a) the KV cut removes only the attention layers' share (about 1 in 4 layers in Qwen3.5) and the recurrent-path cut removes most of it, and (b) the damage also decays after release, because a residual-stream error at past positions is not re-read except through KV.
    So (b) separates KV storage from both rivals, and (a) separates the two rivals.
  estimand: "Primary: the fraction of layer-0 4-bit state NLL damage removed by the KV path cut (paired over documents). Secondary: the ratio of excess NLL at 20 half-lives after release to excess just before release."
  poc: >-
    Qwen3.5-2B (dev). 64 held-out documents (gov_report / PG19-style prose, not verdict data), 4K FP prefill (decode-only quantization, as in arXiv:2611.38968), 2K teacher-forced decode tokens scored.
    State arms (4-bit RTN, plus 6-bit no-EF to check that the result is not about blowup), for layers {0,1,2,3} plus 2 late controls: full / KV-cut / recurrent-cut / quantize-then-release, plus FP. About 50 arms; the splices need two parallel residual streams.
    Weight arm: the E-0059 W3 configuration with the layer-0 GDN out_proj rows quantized, on 400 synthetic 8K lookups (wrong-record rate and malformed rate) under full / KV-cut / recurrent-cut.
    Scorer: paired per-document excess NLL vs FP, cluster bootstrap. Expected layer-0 damage is about 0.2 nats (0.8B figure in 2611.38968), so a paired SE of about 0.015 at n = 64 gives the removed fraction to about +/-0.12.
    Cost: about 8 GPU-h for the splices (L40S), about 2 GPU-h for the weight arm.
    Conditional step 2, only if the hypothesis wins: a KV-exposure-weighted state/W bit score vs PACE mixed 4/8, DAMP and GGA+PW at matched stored bytes (including scales and buffers) on Qwen3.5-4B, scored on fresh GSM8K-thinking (cap rate and accuracy) and 32K lookup, about 35 GPU-h. Total about 45 GPU-h, under the 64 GPU-h cap.
  win_kill: >-
    WIN: KV-cut fraction lower bound > 0.40 AND release-persistence ratio lower bound > 0.3. Basis: the rivals predict < 0.2 and ~0. Then step 2 runs, and decay-lifetime scores are reported as missing the dominant term.
    KILL: KV-cut fraction upper bound < 0.25 AND persistence upper bound < 0.15. The layer-0 anomaly then belongs to the residual-path account, the KV-exposure score is not built, and hybrid allocation stays per-component, with an output-Jacobian score (GGA family) as the comparator to beat.
    MIXED (KV cut removes a lot but persistence is ~0, or the reverse): record it as path-dependent and do not build the score.
    Step 2 WIN: beats PACE at matched bytes with a positive paired lower bound on at least one of the two verdict tasks and no significant loss on the other. Otherwise the mechanism stands but has no method value, and the T-4 allocator uses PACE.
    Charter risk: the splice is a causal intervention, not an additive decomposition of the loss. If the gate reads it as a decomposition (§3), only the release arm and step 2 stand.
```

**Entries that died:**
- **First-pass entry 2 (the decay-filter / noise-shaping account of rounding rules) is dropped.**
  - The full text of arXiv:2609.39185 already gives a discrepancy theory that predicts the ordering of RTN, stochastic rounding and Weyl dither.
  - Its replay measured Weyl/SR error ratios of 0.60–0.68 for short memories and 0.81–0.94 for long ones. My filter account predicts the opposite: under a long-memory low-pass filter, a low-discrepancy sequence should gain most.
  - Its prediction that the ranking flips with bit width is a bit-width variant. The paper also shows no monotone trend across formats.
  - The decay-stall threshold is already analysed in arXiv:2611.12127.
  - E-0050 can be read either way: removing reversals and shrinking the error tie each other, which neither confirms nor refutes the direction account.
- **A candidate that came up in stage 2 is also dropped: upstream and KV errors adding super-additively on record identity.** E-0058's overlapping rescues (W4 alone about 4 excess wrong records, K2 alone about 5, both 16–19) set against arXiv:2611.38968's "weakly super-additive" errors made it look promising. But testing it is an additivity analysis, which §3 of the charter excludes. The evidence is also only 19 items, and E-0056 says most rescues do not move the mean margin of the selected heads across zero, which weakens a margin mechanism.

**What I could not verify:**
- For most papers I read only the abstract.
- arXiv:2611.38968's layer-0 numbers (38% / 80%, Spearman values) come from a search snippet plus its HTML; I did not see its tables.
- The claim attributed to Jiang (protecting the first three layers matches a learned allocation) is second-hand.
- How PACE picks its 8-bit heads is not stated on its abstract page.
- GateSight is known only from search snippets.
- The GPU-hour figures are my own throughput estimates, not measurements.

```searches
searches:
- {query: "GateSight hybrid linear attention recurrent gate signals predict KV cache entries", where: "web / arXiv", hits: ["arXiv:2610.14754 GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", "arXiv:2611.08133 Beyond K/V Caches: Cross-Model State Handoff in Hybrid Linear-Attention LLMs"], open: "Predicts which KV entries are useful from GDN signals; does not test how errors travel from recurrent layers into KV content."}
- {query: "Qwen3.5 Gated DeltaNet first layer role short convolution attention keys layer 0 quantization sensitivity", where: "web", hits: ["arXiv:2609.04098"], open: "No account of why the first GDN layer dominates sensitivity."}
- {query: "(full text) arXiv:2609.39185 discrepancy analysis, bit width, decay", where: "arXiv HTML", hits: ["arXiv:2609.39185"], open: "Theory assumes no decay and a constant write; it predicts the ordering of rules only; bit width is not modelled; error feedback is not compared."}
- {query: "(abstract) arXiv:2610.29545 PACE head selection", where: "arXiv", hits: ["arXiv:2610.29545"], open: "How error retention is measured is not stated on the abstract page; per-layer behaviour is not given."}
refs:
- {id: "arXiv:2610.14754", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", url: "https://arxiv.org/pdf/2610.14754", checked: "2026-12-09"}
- {id: "arXiv:2611.08133", title: "Beyond K/V Caches: Cross-Model State Handoff in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/pdf/2611.08133", checked: "2026-12-09"}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/abs/2610.29545", checked: "2026-12-09"}
- {id: "arXiv:2609.39185", title: "Low-Discrepancy Dither for Quantized Recurrent State Caches", url: "https://arxiv.org/html/2609.39185", checked: "2026-12-09"}
papers:
- {id: "arXiv:2609.39185", title: "Low-Discrepancy Dither for Quantized Recurrent State Caches", date: "2026-09", result: "Weyl below SR in all 15 main cells (weakest lower bound 2.4%, Granite 1B FP8); Weyl/SR error ratio 0.60-0.68 for 10-100-step memories vs 0.81-0.94 for the longest; Weyl loses to SR under Hadamard INT4 (KL 0.235 vs 0.166) and its advantage mostly disappears with periodic checkpointing on hybrids", assumption: "discrepancy bound derived for no decay and a constant write", endpoint: "KL to the full-precision model on Mamba-1/2, Granite-4.0-H, Falcon-H1 (130M-1.4B)", open: "bit-width and decay dependence not modelled; no error-feedback comparison; small models only", contradicts: "arXiv:2611.01864"}
- {id: "arXiv:2610.14754", title: "GateSight", date: "2026-10", result: "GDN signals (beta, g, ||v||) from up to six preceding GDN layers predict per-head KV-entry utility for query-agnostic eviction (from snippets only, unverified)", assumption: "recurrent memory anticipates attention memory", endpoint: "eviction quality in GDN hybrids", open: "whether perturbing recurrent writes changes the content carried by KV entries", contradicts: ""}
```

Sources:
- [GateSight](https://arxiv.org/pdf/2610.14754)
- [Beyond K/V Caches](https://arxiv.org/pdf/2611.08133)
- [PACE](https://arxiv.org/abs/2610.29545)
- [Low-Discrepancy Dither](https://arxiv.org/html/2609.39185)
- [GDN survives 4-bit](https://arxiv.org/pdf/2609.04098)
- [Joint KV/State](https://arxiv.org/pdf/2611.38968)
