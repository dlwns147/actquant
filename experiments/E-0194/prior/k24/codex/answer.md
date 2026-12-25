```text
VERDICT: GO — Whether a prompt-length-derived precision cutoff preserves answer quality against calibrated allocation at equal peak memory remains open; size unknown. Measure that gap first.

Steps
1. Observe prompt length and available KV bytes before generation.
2. Calculate the largest affordable number k of higher-precision layers.
3. Assign those bits to the final k attention layers.
4. Freeze the assignment throughout decoding.

Closest work

Alignment Collapse Under KV Cache Quantization (November 2026 revision)
https://arxiv.org/pdf/2606.09864
Appendix Table 34, Mistral-7B, 3-bit, layers quantized:
“Layers 0–15 First-k 76.3%”
“Layers 16–31 Last-k 21.1%”
Directly tests step 3. Protecting the final half produced 55.2 percentage points MORE refusal flips than protecting the first half. This is a safety diagnostic, not general answer accuracy. No length-dependent selection.

Unsloth Studio #11083 (September 2026)
https://github.com/unslothai/unsloth/pull/11083
What changed: “Studio holds back the last full-attention layer”
Implements steps 3–4 with k=1, independent of available bytes.

KV-Kaizen (September 2026)
https://arxiv.org/pdf/2609.37988
Figure 1: “The configuration is fixed during generation, including at prefill time.”
Context-conditioned, budgeted per-layer decisions already exist. A trained selector chooses precision, rank and reuse under a bits-per-token target.

MultiAlloc (October 2026)
https://arxiv.org/pdf/2610.18642
Appendix A.4: “Each model–dataset pair is profiled for the corresponding target KV-cache budget”
Static allocation across layers and tokens. Table 2 reports 25.85 versus 25.58 LongBench-v2 for layer-only at 423 MB. No request-specific cutoff.

MetaKV (September 2026)
https://arxiv.org/pdf/2609.07966
§2.3: “METAKV selects the best KV cache compression configuration for a given prompt.”
Predicts peak memory and latency across configurations. At 30 MB, constrained success improves 10–13 percentage points over static selection (§3). No suffix allocation.

Need and comparison

The need is real for constrained inference servers and local MLX users. Compare against MultiAlloc, KV-Kaizen, uniform precision, and equal-byte first-k and sensitivity-ranked layers. Sweep prompt lengths and measure actual peak bytes, completed-answer accuracy and overflow frequency. Prompt length alone cannot guarantee a generation-time cap without reserving output space. Derive when suffix ordering is optimal; Table 34 already challenges its generality.

File IDs (* = project listing only)

arXiv:2505.18610v2 | part | progressive block precision changes during decoding *
arXiv:2505.18610 | part | progressive precision, step 4 *
arXiv:2510.01290 | part | thought-dependent precision, step 4 *
arXiv:2610.25431 | part | layer token budgets, step 3 *
arXiv:2502.04420 | part | offline sensitivity-ranked layer widths, steps 2–3
OpenReview:b6qQmQ2F13 | part | memory-optimal compression choice, step 2 *
arXiv:2510.10964 | part | model-scale-dependent compression choice *
arXiv:2501.19392 | different | predictive residual coding, step 3 *
arXiv:2609.07966 | part | prompt-specific configuration, steps 1–2
arXiv:2611.29497 | part | online utility allocation, step 4 *
arXiv:2609.02029 | part | head residency, step 3 *
arXiv:2607.16892 | part | output-length reservation, step 1 *
arXiv:2509.08315 | part | evolved layer token budgets, step 3 *
arXiv:2608.23599 | part | importance-driven precision demotion, step 4 *
arXiv:2603.08727 | part | adaptive token and layer management, step 3 *
arXiv:2611.38968 | different | uniform cache and recurrent widths *
arXiv:2612.22714 | part | query-calibrated key precision, step 3 *
arXiv:2608.28911 | part | semantic importance allocation, step 3 *
arXiv:2609.24298 | part | calibrated bit-rank allocation, step 3 *
arXiv:2512.01953 | part | context-specific model/cache frontier, step 2 *
2026.eacl-industry.9 | part | same global frontier *
ACL:2026.eacl-industry.9 | part | same global frontier *
doi:10.18653/v1/2026.eacl-industry.9 | part | same global frontier *
2026.findings-acl.201 | part | joint eviction and precision search *
ACL:2026.findings-acl.201 | part | joint eviction and precision search *
acl:2026.findings-acl.201 | part | joint eviction and precision search *
arXiv:2606.09864 | part | exact prefix/suffix intervention, step 3
arXiv:2609.37988 | part | learned context-dependent frozen widths, steps 2–4
arXiv:2606.24033 | part | RoPE-sensitive bit allocation, step 3 *
arXiv:2605.08317 | part | rate-distortion eviction and quantization, step 3 *
arXiv:2610.18642 | part | offline budgeted layer/token assignment, steps 2–4
arXiv:2606.26875 | part | adaptive layer token quotas, step 3 *
arXiv:2609.33536 | part | pressure-dependent fidelity, step 4 *
OpenReview:Ha1JYBbjAn | part | per-head precision assignment, step 3 *
arXiv:2611.10096 | part | coordinated agent cache precision, step 3 *
arXiv:2506.08018 | part | offline gradient-ranked layers, step 3; PDF inaccessible, HTML opened
arXiv:2605.06675 | part | calibrated rate-distortion head allocation, step 3
arXiv:2610.05685 | part | precision versus retained count, step 3 *
arXiv:2512.19206 | part | query-aware precision assignment, step 3 *
arXiv:2612.18060 | part | workload-driven precision changes, step 4 *
arXiv:2612.14202 | part | execution framework for mixed policies, step 4 *
arXiv:2607.16184 | different | runtime expert-weight precision, step 3 *
arXiv:2605.18475 | different | global weight-bit allocation, step 3 *
arXiv:2208.11580 | different | budgeted parameter compression, step 3 *
```