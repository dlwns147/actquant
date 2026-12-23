```text
ANSWERED

[DAMP](https://arxiv.org/pdf/2608.27513), August 2026, §§5.1–5.2, Appendix A.1–A.4, Algorithm 1, implements the method as stated.

1. Collect exact recurrent-state trajectories and decay factors.
2. For each layer and head, construct candidate value scalings and permutations. Simulate quantized writes and measure reconstruction errors in the original coordinates (Eq. 14).
3. Weight errors by their persistence over 256 subsequent updates, select protected FP16 channels, and minimize held-out distortion separately per head (Eq. 16).
4. Freeze the selected transformations and implement them in the recurrent inputs and fused update-and-requantize kernel.

For a shared incoming state S, the update error [Q(S′)−S]−[S′−S] equals Q(S′)−S′ exactly. DAMP therefore measures local update distortion. It does not fit a signed correction to the update itself or measure divergence between independently evolving trajectories. Those narrower specifications would remain open.

[Preserving Updates](https://arxiv.org/pdf/2610.15709), October 2026, §3.2 Eq. 9, directly detects reversed updates and changes rounding direction using model-wide thresholds. Appendix Table 5 finds 68–96.4% lost INT4 updates. Table 7 gives GDN 8K perplexity 79.76 uncorrected, 63.15 direction-corrected, 27.64 with low-rank bypass, 26.85 combined.

DAMP Table 1 already tests calibrated transformations. Qwen3.6-35B AIME 2026 rises from 18.48% to 63.98% at identical nine-bit storage, then 83.82% with 9.9-bit mixed precision. INT4 scaling alone fails. The effect is real and precision-dependent.

Compare against DAMP and [STEPQuant](https://arxiv.org/pdf/2609.38169), September 2026, Table 6, whose nominal six-bit allocation and dual-axis fitting reach 84.51% versus FP32 84.61% on three reasoning tasks. Charge actual storage and calibration separately.

arXiv:2611.38968 Joint KV/state: part — online residual feedback, no fitted head correction.
arXiv:2610.15139 Dynamic Scaling: part — calibrates scales, diagnoses feedback.
arXiv:2611.01864 Quantizing Recurrent LMs: part — decay-ranked promotion and stochastic rounding.
arXiv:2610.29545 PACE: part — buffers updates and changes grouping.

Opened all four listed papers and their appendices, DAMP, Preserving Updates, STEPQuant, LeapQuant and When Quantization Breaks Memory. Nine web searches. Other search hits listing-only. No selected PDF failed.
```