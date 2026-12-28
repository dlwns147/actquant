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