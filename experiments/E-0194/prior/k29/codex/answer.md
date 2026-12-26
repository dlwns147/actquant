```text
VERDICT: STOP

The core allocation rule is published. A production implementation also supplies the proposed randomized low-bit cache. Combining them leaves an engineering validation question, with no demonstrated advantage requiring a new allocation method.

Steps
1. Observe prompt length and available runtime memory before prefill.
2. Select a low-bit attention-cache format using randomized block signs.
3. Store compressed KV from the first token.
4. Preserve higher recurrent-state precision throughout generation using the remaining budget.

Closest works

Shin, November 2026
https://arxiv.org/pdf/2611.38968
§4.5, Eq. 14 optimizes both widths under exactly the length-dependent shared budget. §8 explicitly recommends “bits should be removed from the KV cache first and the state should keep its bits.” Algorithm 1 quantizes before appending. The codec uses asymmetric uniform groups. Appendix C reports the joint grid. Long-context footprints extrapolate short-context losses.

Hidalgo Mora and Lehr, December 2026
https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html
“How the Format Works” states “Before quantizing, we flip its signs at random and apply a Walsh-Hadamard transform.” Octave KV implements packed prefill and decode, including four 64-dimensional key blocks, while preserving fixed Gated DeltaNet state. Its format is configured at startup.

Wang et al., September 2026
https://arxiv.org/pdf/2609.07966
§2.3 states “METAKV selects the best KV cache compression configuration for a given prompt.” Figure 2 reports 0.10–0.13 higher constrained success at 30 MB. Selection excludes recurrent precision.

Maximov et al., October 2026
https://arxiv.org/pdf/2610.36950
§3.1 states “the recurrent state is kept exact.” DCKV restores the prompt cache before decoding and exempts boundary tokens.

Weng et al., November 2026
https://arxiv.org/pdf/2611.12127
Table 1, Qwen3.5-9B sampling, FP32→bf16: “×1.265 (7e-16) 118→223 85.6→70.8”. Higher state precision protects reasoning accuracy. Stochastic rounding offers another solution.

Need and strongest comparison

INCloud already serves Octave KV in production. The practical need is real. Compare against Shin’s length-dependent frontier implemented with Octave KV and FP32 state, plus stochastic-rounded bf16. Charge actual packed peak, feedback buffers and generated-token growth. Prompt length alone cannot guarantee the generation budget. The incremental benefit of automatic selection over this combination is unknown.

File IDs — † indicates listing-only evidence. All five primary sources opened.

arXiv:2611.38968 | same | Joint budget and state-preserving allocation, steps 1–4.
arXiv:2610.36950 | part | Exact state, restored prompt KV.
arXiv:2609.07966 | part | Per-prompt budget selection.
arXiv:2611.12127 | part | Persistent state precision.
arXiv:2609.30950 | part | State distortion allocation only.
arXiv:2610.18642 | part | Budgeted KV precision only.
arXiv:2612.29580† | part | Selective FP32 state protection.
arXiv:2612.07603† | part | Exact running state, compressed resting state.
arXiv:2610.39931† | part | State allocation and write precision.
arXiv:2608.27513† | part | Decay-aware state precision.
arXiv:2609.38169† | part | Lifetime-dependent state precision.
arXiv:2610.15709† | part | Protects recurrent updates.
arXiv:2609.39185† | part | Randomizes state rounding.
arXiv:2610.29545† | part | Four-bit recurrent encoding.
arXiv:2611.07552† | part | Compresses recurrent memory.
arXiv:2611.01864† | part | Recurrent quantization.
arXiv:2610.15139† | part | State quantization feedback.
NeurIPS2026-LCFM-173810† | part | Same scale–state mechanism.
sglang#51531† | part | Running-state dtype consequences.
github:tomalmog/carrykernel† | part | State error feedback.
arXiv:2605.08114† | part | Randomized KV error analysis.
arXiv:2609.38121† | part | Adaptive KV transform.
arXiv:2605.17757† | part | Offline KV rotation.
arXiv:2608.02691† | part | Output-aware KV rotation.
arXiv:2608.14191† | part | Transform-coded KV.
arXiv:2612.16389† | part | Streaming KV quantization.
arXiv:2605.06675† | part | KV rate–distortion allocation.
arXiv:2605.08317† | part | KV eviction–precision allocation.
arXiv:2502.04420† | part | Layerwise KV widths.
arXiv:2505.18610v2† | different | Progressive precision during generation.
arXiv:2505.18610† | different | Same progressive schedule.
arXiv:2603.08727† | part | Memory-constrained KV management.
arXiv:2610.25431† | part | Allocates across decoder layers.
arXiv:2609.37988† | part | Context-dependent KV selection.
arXiv:2612.18060† | different | Reclaims KV during serving.
arXiv:2612.14202† | part | Executes mixed KV policies.
arXiv:2607.16892† | part | Reserves for uncertain output length.
arXiv:2612.17776† | different | Joint prefix checkpoint reuse.
arXiv:2609.02029† | part | Hybrid KV residency budget.
OpenReview:b47jrUdTcU† | part | Hybrid KV retention.
arXiv:2610.14754v2† | different | State guides KV eviction.
arXiv:2512.01953† | different | Weight–KV allocation.
ACL:2026.eacl-industry.9† | different | Same weight–KV study.
2026.eacl-industry.9† | different | Same weight–KV study.
doi:10.18653/v1/2026.eacl-industry.9† | different | Same weight–KV study.
OpenReview:b6qQmQ2F13† | different | Precision versus reasoning compute.
arXiv:2510.10964† | different | Same reasoning-budget tradeoff.
rStation:kv_cache_pareto_frontier/9† | part | Measures hybrid memory crossover.
rStation:kv_cache_pareto_frontier/8† | part | Hybrid KV cost frontier.
rStation:kv_cache_pareto_frontier/4† | part | Low-bit hybrid decode reads.
rStation:kv_cache_pareto_frontier/1† | part | Mixed KV page precision.
```