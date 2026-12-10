**K2 — REJECT as written. Class: strong.** The question could change which KV cache a hybrid model uses for long reasoning. Its WIN rule can declare dither the winner while leaving a more accurate codec at the same measured peak untested.

The novelty search changes the premise. HyperQuant already applied subtractive dither to attention keys and values. Its 2.0-bit Llama-3.1-8B ablation gives a concrete rival prediction. Adding dither to the unrotated quantizer improved perplexity from 10.089 to 9.622. Haar rotation alone reached 9.557, and adding dither to that rotation worsened it to 9.685 despite removing measured bias. The open question is whether **generated-answer accuracy reverses that ranking** for a packed hybrid cache under a progressive schedule. HyperQuant’s dither hook returns reconstructed BF16 tensors, so that ablation supplies no matched-peak answer on K2’s workload. [HyperQuant §3.4 and Table 6](https://arxiv.org/html/2606.23406v1#S6.T6) · [Released KV implementation](https://github.com/moonmath-ai/HyperQuant/blob/main/hyperquant/kv_quant.py#L22-L34)

The decisive counterexample is a fitting SealKV that beats both dither arms while progressive dither beats progressive RTN on hybrid MATH and has the same direction on dense countdown. If the optional SealKV arm is omitted, that outcome satisfies WIN and selects the wrong codec. An offset-only implementation also leaves the rival intact. SealKV’s Algorithm 1 protects a BF16 sink and recent window and applies trellis coding to sealed blocks. Its Qwen3-8B traces attribute 38% of two-bit key attention-output error to the first 16 tokens, giving a concrete reason those features could change the ranking. A deployment win requires a paired advantage over **both** the progressive incumbent and the strongest codec that fits the measured cap, counting protected tokens, metadata and workspace. [SealKV §3, Algorithm 1 and Figure 4](https://arxiv.org/html/2612.02036v1#S3)

E-0078 establishes that the schedule is a serious incumbent. It recovered 10.8 accuracy points over static KV2, with 17 gains and four losses on 120 hard MATH items. Its 97.8 MiB match was per-sequence KV at the cap. The proposed batch-24 whole-engine peak remains unmeasured. Using the observed 21/120 discordance as a planning assumption gives a paired 95% half-width of about **5.8 points** on 200 fresh items near a tie. That can resolve a gain comparable to E-0078’s. It cannot reliably distinguish a three-point gain from zero, and excluding a six-point gain would be marginal. The decision units are all 200 paired answers, including items that finish before the switch. The dense check can support transfer of the direction, but it cannot rank a codec absent from its arms.

```gate
gate:
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-10. Searched attention KV cache with subtractive dither, randomized rounding, random shift, shared randomness and Voronoi dither. Searched HyperQuant KV ablations and release, SealKV two-bit caching, and PM-KVQ progressive long reasoning. Searched internal claims, outcomes, graveyard and literature for dither, bias correction, progressive KV and codec aliases."
  nearest: "arXiv:2606.23406 §3.4 Eq. 3 and §6.2 Table 6, released hyperquant/kv_quant.py. arXiv:2612.02036 §3 Algorithm 1. arXiv:2505.18610 progressive long-CoT schedule. Internally C-0159 parked, E-0078 done/exploratory. C-0153 parked, E-0067 done on recurrent state. E-0091 partial on dense static KV."
  shown: "Subtractive dither on attention KV and its interaction with rotation at 2.0 bits are published. E-0078 tested progressive RTN against static RTN on hybrid answers. E-0067 tested repeatedly rounded recurrent state. E-0091 establishes dense KV2 failures. None tested packed KV dither against the strongest fitting codec on these answers."
  open: "Does static or progressive packed scalar dither improve paired hard-MATH accuracy over both progressive RTN and the strongest fitting two-bit codec at the same batch-24 whole-engine peak?"
  reason: "A fitting SealKV can beat dither while dither beats progressive RTN and passes the dense direction check. The optional comparator lets this outcome earn WIN. An offset-only proxy omits the protected sink, window and trellis code that could deliver the rival's advantage. This is a decision-rule failure independent of the eventual fit measurement."
  contribution: "A win against both incumbents would justify selecting dither for the tested hybrid long-reasoning budget. A decisive loss would retain the better fitting incumbent and retire this scalar-dither configuration for that workload."
```

```searches
searches:
- {date: "2026-12-10", query: "attention KV cache subtractive dither randomized rounding random shift Voronoi dither HyperQuant KV bias correction ablation", where: "Web, arXiv and official GitHub release", found: ["arXiv:2606.23406"], conclusion: "Attention-KV subtractive dither already has a two-bit rotation-by-dither ablation. The packed hybrid long-reasoning comparison remains open."}
refs:
- {id: "arXiv:2606.23406", title: "HyperQuant: A Rate–Distortion-Optimal Quantization Pipeline for Large Language and Diffusion Models", url: "https://arxiv.org/abs/2606.23406", verified: true, checked_at: "2026-12-10"}
papers:
- {id: "arXiv:2606.23406", date: "2026-06", result: "Table 6, E8 KV at 2.0 bits on Llama-3.1-8B: dither improves unrotated PPL from 10.089 to 9.622. Haar alone reaches 9.557, Haar plus dither 9.685.", assumption: "Subtractive lattice dither removes input-dependent reconstruction bias in expectation over the dither.", endpoint: "WikiText-2 perplexity and per-vector bias with BF16 weights.", open: "Generated-answer accuracy for packed fixed-width dither with progressive precision at a matched whole-engine peak.", contradicts: "K2's literature premise that subtractive dither had only been tested on recurrent state."}
```