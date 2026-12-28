# Codex: STOP
```text
VERDICT: STOP
Published settings can change the comparison. On Qwen3.5-4B AIME, doubling forgetting improves accuracy by 0, 6.7 and 20 percentage points at 8K, 16K and 34K respectively. The ranking change under this exact W4 memory cap is unknown.

Closest works and settings

Items — Cannot Forget, Cannot Stop, Dec 2026
https://arxiv.org/pdf/2612.29580
Appendix B: “we bin each problem by the mean length of its first four fp32 responses and compute comparisons solely on the remaining four.”
Table 8: 4B excess BF16 budget hits rise from 7.2 points at 8–16K to 20.6 above 24K. Use independent selection seeds and retain nonfinishers.

Metric — Same paper, Appendix B: answers already present explain 14.9 of 37.9 excess budget-hit points on 9B. Report answer reached and natural completion separately.

Added forgetting — Forget Faster, Think Shorter, Nov 2026
https://arxiv.org/pdf/2611.40077
Table 10, 4B AIME, κ=2, 2/4/8/16/34K: “0.0 +1.7 0.0 +6.7 +20.0”. Test κ=1 alongside 2 across allocations.

GGA+PW — Oct 2026
https://arxiv.org/pdf/2610.39931
§4: “all budgets retain 32 FP16 heads.” Restore this option wherever affordable. Its isolated effect is unknown.

State codec — Same paper, Tables 1/7: GGA@4 scores 50.92 versus 69.83 with PW-S8, costing 5.784 effective bits. Inherited correction clip .5 and λ=.05 remain unverified.

Weights — Same paper uses BF16 weights. AWQ4 interaction unknown.

Sampling — Same paper matches 1/.95/20, uses five AIME samples and 100K output. Inherited engine settings unverified. The model card additionally specifies presence penalty 1.5.
https://huggingface.co/Qwen/Qwen3.5-4B

S — Joint KV-Cache and Recurrent-State Quantization, Nov 2026
https://arxiv.org/pdf/2611.38968
§6.6: “the joint (KV4,S6) cell from 0.100 to 0.555” with feedback. Charge its additional 16 bits and recalibrate the feasible PW grid.

KV code — KIVI, Feb 2024
https://arxiv.org/pdf/2402.02750
Table 5, GSM8K: “32 20.77” versus “128 17.29”. Different model, unknown transfer.

Exact window / PM-KVQ — Jul 2026 revision
https://arxiv.org/pdf/2505.18610
§3: “storing the first token in INT16”. §4 uses {2,4} or {4,8} and channel rescaling. Port penalty unknown.

Cap — No matched measured peak found.

Practice — Hybrid inference developers already protect slow heads. Compare native GGA+PW, decay-ranked protection and recalibrated uniform allocation at measured equal bytes.

IDs — remaining entries listing-only unless quoted above. No cited PDF failed.

2612.29580 | part | slow-head protection and independent length bins
2611.40077 | part | global decay intervention and budget interaction
2610.39931 | part | gradient allocation with FP16 pivots
2611.38968 | part | joint uniform grid with residual
2402.02750 | part | grouping and residual ablations
2505.18610 | part | progressive KV allocation
2505.18610v2 | part | revised allocation and scaling
2608.27513 | part | decay-based state precision
2609.38169 | part | propagated state sensitivity
2609.30950 | part | readout-weighted state distortion
2611.12127 | part | rounding-induced completion loss
2610.15709 | part | preserving lost writes
2610.29545 | part | buffered state rounding
2611.01864 | part | correlated rounding errors
2610.15139 | part | scale-state feedback
NeurIPS2026-LCFM-173810 | part | scale-state feedback
2609.39185 | part | alternative state rounding
2612.12939 | part | memory-length sensitivity correction
2608.30386 | part | decay-based checkpoint compression
2611.07552 | different | projected recurrent storage
2606.00206 | part | correct answers before termination
2612.11997 | part | forced-answer recovery
2612.12635 | part | forced termination
2610.19934 | part | stopping failure after pruning
2606.02011 | part | commitment versus path failure
2606.02011v2 | part | commitment versus path failure
2611.37751 | part | termination-sensitive quantization
2610.18642 | part | budgeted KV sensitivity
2502.04420 | part | layerwise KV precision
2512.01953 | part | joint weight/cache budgets
2026.eacl-industry.9 | part | joint weight/cache budgets
ACL:2026.eacl-industry.9 | part | joint weight/cache budgets
doi:10.18653/v1/2026.eacl-industry.9 | part | joint weight/cache budgets
OpenReview:Ha1JYBbjAn | part | precision allocation interactions
2605.19537 | part | inherited backend reproducibility
```

# Claude: GO
```
VERDICT: GO
Still open: which GDN heads can forget (by lower state width or a faster decay κ) at a fixed packed-byte cap, and whether that lifts solving or only finishing once the state is 2–8 bit. Nobody has measured this per head (size unknown, so it is the first measurement). For unquantized models with every head edited, the "solving or finishing" part is answered: finishing.

Closest works:
- arXiv:2611.40077 (2026-11, HTML opened). Every head gets the same edit, A_h += ln κ. §4.3: "most of the 2B model's net gain of 50 questions comes from responses that now finish"; accuracy on finished responses "fell in eight of the nine development settings" (Limitations). Table 1, 2B MATH-Dev: budget hits 32→20 %, finished accuracy 97.8→95.0 %. Limitations list "edits restricted to some layers" as untested. It differs at the per-head step and has no quantization.
- arXiv:2612.29580 (2026-12, HTML opened, first 100K characters). §4.3: decay alone predicts each head's update loss, rank correlation "at least 0.96". Keeping "the slowest 10% in fp32 removes most of the degradation, whereas … a random 10% … removes none" (88 % [77, 99]). Table 10: finished-only accuracy is flat or rises, so the loss is non-finishing. Only bf16/fp16 state, no byte cap.
- arXiv:2608.27513 DAMP (abstract only): decay-based error retention picks key channels for FP16, the rest INT8, offline.
- QBitDelta (Research Square rs-12098009; seen only in a search snippet, the page would not open): per-head bits from error survival, no accuracy needed; "scalar decay alone reproduces >96 % of bit choices"; reported on KL and RACE, no long generation.

Ids:
2611.40077 part (head step) | 2612.29580 part (bit width, cap) | 2608.27513 part (task) | 2610.39931 part (cost is gradient-based, not about forgetting) | 2611.38968 different (uniform widths) | 2609.30950 part (NLL only) | Jeevash23 part (imposed half-life, short text) | NeurIPS2026-LCFM-173810 part (per layer) | 2609.04098 different | 2608.30386 different | 2610.15709 different | 2610.14754 different | 2510.08525 part (KV heads, RL) | 2606.02011v2 part (weights) | 2612.11997 part (weights) | 2609.33477 different | 2612.07603 different | liquid-antidoom different

Need: it is real. Deployers choose per-head state width today by decay or error-survival rules (DAMP, QBitDelta, 2612.29580), or apply κ to all heads. None of these is checked on long-output accuracy at a byte cap.
Baseline to beat: per-head width from decay alone (the slowest heads get more bits), plus κ = 2 on every head, at equal bytes. The plan should also report finished-only accuracy, as in 2611.40077 Table 1.

Settings:
- Sampling: 2611.40077 and the Qwen3.5 card use presence penalty 1.5 (Table 2), which ours does not state. 2612.29580 uses temperature 0.6. Both move length and loops. OPEN, inherited.
- Cap: 2611.40077 uses 34K, and its κ gain lives in cap hits (32→20 %). Our shorter class lengths should show the effect more.
- Items: we drop items the original never ends. That removes exactly the unfinished pool where κ gained (79 of 161). This favours a no-κ result.
- κ = 2 was picked on unquantized bf16 with an fp32 state. Low-bit state already raises hits (+21.4 pp for bf16 alone), so the right κ may differ. Inherited.
- Metric: unfinished counts wrong, as in 2611.40077. Forcing an answer recovers a median 20 % of lost accuracy (2612.11997), so report it beside, as planned.
- Exact window: PM-KVQ's paper also keeps the first token exact.
- Weights W4, KV code, PW codec, clip/λ: no published work sets these otherwise for this question.
Not opened: QBitDelta (snippet only); DAMP full text (abstract only); 2611.40077 Limitations and 2612.29580 App. D seen only in part.
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077) · [2612.29580](https://arxiv.org/html/2612.29580) · [DAMP 2608.27513](https://arxiv.org/abs/2608.27513) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [2612.11997](https://arxiv.org/abs/2612.11997)

