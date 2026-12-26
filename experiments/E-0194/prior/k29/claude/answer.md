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
