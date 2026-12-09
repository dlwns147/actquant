# E-0069 — feasibility check for C-0154 (does post-release damage of an early GDN state error travel through historical KV?)
kind: feasibility (PARK from the value gate; no win / kill predictions; not a result on C-0154)
source: scouts/261209-1525-hybrid-kv-transfer-Mgu1 K2 (Codex PARK strong; Claude PASS moderate)
Where: gs15, one GPU freed by E-0067 (GPU 3 after E-0067-chain-g3 ends); <= 6 GPU-h.

## What this check measures (development documents only; no verdict data)
Qwen3.5-2B, weights / KV BF16, native FP32 state except the perturbed layer. 64 held-out long documents (PG19 / gov_report
style, not used elsewhere), 4K FP prefill, then teacher-forced decode of 2K tokens with layer-0 GDN state stored at
4-bit RTN (decode only) for decode steps [0, T_r), FP afterwards (release at T_r = 1K, the state restored to the FP
trajectory's state at T_r).
1. Signal: per document, excess NLL vs FP in windows before release and at 1-2, 5, 20, 100 half-lives after release
   (layer-0 half-lives measured from the gates); paired SE at n = 64. Also with layer 0 -> layers {1, 2} and one late
   layer (control), and 6-bit no-EF (blow-up check).
2. The decisive splice (Codex): at T_r, from the perturbed snapshot, replace ONLY the attention KV rows written during
   [0, T_r) with their paired clean rows, keeping every recurrent and conv state; and the reciprocal swap (perturbed
   KV rows into the clean snapshot). Implement with two lockstep streams; verify by a no-op splice (identical NLL).
3. Precision: the fraction of the post-release tail removed by the KV swap and carried by the reciprocal swap, with
   paired bootstrap intervals at n = 64; the n needed for +/-0.12.
4. Cost per document per arm; projected GPU-h for the full test (and for a W arm on the calibrated AWQ/GPTQ W3 path).

## Decision after it
A prereg for C-0154 is written only if (a) the post-release excess NLL at >= 20 half-lives has a lower 95% bound > 0
(a tail exists), (b) the KV-swap and reciprocal-swap fractions are each resolvable to +/-0.15 at an affordable n,
(c) the full test fits <= 64 GPU-h. If no tail exists (a fails), C-0154 parks: the decay-lifetime account holds here.
