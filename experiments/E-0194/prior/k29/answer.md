# Codex: STOP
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

# Claude: GO
```
VERDICT: GO — I found no published work that sets KV bits per request from prompt length and the memory budget, then gives the leftover bytes to recurrent-state precision. Nobody has measured the gain over the fixed split "4-bit KV + 8-bit state" from 2611.38968 at matched packed peak memory with long generation (size unknown, so that is the first measurement).

Steps of the method: (1) observe prompt length L and budget B at admission; (2) pick the KV width so a sign-randomized block codec fits; (3) apply it from token 0, prefill included; (4) give the rest of B to state precision for the whole decode.

Closest works
- arXiv:2611.38968 (2026-11, HTML opened; the PDF would not decode). Shares steps 2 and 4 in kind. §3.3: "Below T⋆ the recurrent state is the larger memory; above it the KV cache dominates… a single quantization policy cannot be optimal across context lengths." §6.3: "the state should be the last memory to lose bits." It differs at steps 1–3. Bits come from an offline grid and Pareto search, not a per-request rule. The codec is KIVI-style asymmetric groups, with no rotation. §8: "Quantization is simulated"; "the joint cell itself was not evaluated on GSM8K". Best cell: Qwen3.5-4B, 4-bit KV + 6-bit state with error feedback, 32 % of bf16 memory, GSM8K 0.555 vs 0.600.
- TurboQuant, arXiv:2504.19874 (2025-04, v1 HTML opened). Shares steps 2–3 (a rotation codec that quantizes during streaming generation). §3.1 builds the rotation by "QR decomposition on a random matrix". The sign-flip + Hadamard form appears only in community ports (listing only). Dense models only. LongBench at 2.5 bits: 49.44 vs 50.06.
- SGLang elastic pool (pytorch.org blog, 2025-12, opened). Shares step 4 in bytes, not precision: "dynamically adjusts pool sizes under a fixed total GPU memory budget" between the Mamba and KV pools. No precision choice.
- arXiv:2612.07603 StateTier (2026-12, abstract only). An fp32 running state and the KV share "one elastic memory pool". Its file note: a bf16 running state costs −11.1 points on MATH-500.

Ids from the files
- 2611.38968 part (step 1)
- 2612.07603 part (step 2)
- 2610.39931 part (state-only allocation; abstract only)
- 2609.38169 STEPQuant part (fixed-budget state bits; snippet only)
- 2610.36950 different (learned transform for stored prompt caches)
- 2609.38166 different (state only)
- 2610.18642 different (KV only)
- 2512.01953 part (weights and KV, dense model)
- 2609.07966 part (one configuration at admission, dense model)
- 2612.18060 part (dynamic KV precision, no state)
- 2612.14202 different
- 2605.17757 / 2609.38121 / 2605.08114 part (codec only)
- 2610.05685 different
- 2606.15007 / 2604.12374 part (fp16 state with stochastic rounding, no trade against KV)

Is the need real? Yes. Community TurboQuant reports on Qwen3.5-27B: linear-attention state 5,421 MB vs KV 3,614 MB (listing only). The state is the part that cannot be compressed, so KV-only codecs save less. Today people run vLLM or SGLang with FP8/bf16 KV and an fp32 or bf16 state, and split pools by hand (--mamba-full-memory-ratio) or with the elastic pool.

Baselines a plan must beat, at equal measured peak:
(a) 2611.38968's fixed 4-bit KV + 8-bit state (6-bit with error feedback);
(b) an fp32 running state with FP8 KV (StateTier / SGLang);
(c) the project's GGA+PW state codec at 4 bits.

Caveat: 2611.38968 reports the two errors add almost exactly. If so, a length-aware split reduces to reading two separately measured curves. The theory part is thin, and the value depends on whether long-generation results reorder those curves.
```

