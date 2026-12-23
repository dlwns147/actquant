```text
PARTLY
The causal experiment already exists for bf16. Whether correcting stalled updates alone restores FP32 accuracy across low-bit mixed-precision plans at equal measured bytes remains unanswered. This matters because allocation still affects reasoning after recent writes are protected.

Closest work opened — Cannot Forget, Cannot Stop (December 2026), https://arxiv.org/pdf/2612.29580, Figure 5 and Appendix E.

1. Identify updates that nearest rounding leaves unchanged.
2. Skip only those updates in FP32, reproducing prolonged reasoning.
3. Stochastically round only stalled entries in bf16, recovering FP32-level performance on Qwen3.5-9B and Nemotron 3.5 Lightning. Rounding other entries fails.
4. Separate decay from additive writes. On Qwen3.5-9B, skipping stalled decay costs 37.9 accuracy points, skipping stalled writes gains 0.4. Nemotron shows substantial write loss.

Thus the stall effect is real. The narrower additive-write explanation fails on GDN.

arXiv:2610.15709 Preserving Updates: part — corrects reversals and buffers small writes, evaluates perplexity and recall.
arXiv:2611.12127 Lost in Rounding: part — same-width stochastic rounding and head selection, without isolating stalled entries.
arXiv:2610.15139 Scale-State Feedback: part — isolates scale feedback, leaving substantial rounding damage.
arXiv:2610.39931 Low-Bit GDN: part — compares allocations with recent-write protection, without selectively repairing stalls.
doi:10.18653/v1/2025.findings-acl.551 Q-Mamba: different — reconstructs quantized blocks during calibration.
arXiv:2609.23125 Perplexity Ranks Activation Quantisers: different — tests activation deletion rather than recurrent updates.

Low-bit experiments already run — https://arxiv.org/pdf/2610.15709 (October 2026), Table 7, GDN 8K perplexity falls from 79.76 to 63.15 with directional rounding alone, 26.85 with bypass added, versus FP32 24.19. https://arxiv.org/pdf/2610.15139 §8 reports indiscriminate stochastic rounding worsens scale-yoked INT4 by 6.71 nats.

Strongest direct comparator — GGA+PW-S8, https://arxiv.org/pdf/2610.39931 (October 2026), Tables 1 and 7. Qwen3.5-4B scores 69.83 versus STEP+PW 63.67 and FP32 75.54 at approximately matched compressed budgets (5.784 versus 5.790 bits/value).

Eight live searches. Opened all six listed papers, including Q-Mamba through its indexed PDF after direct access failed, plus the closest new paper, DAMP, STEPQuant, LeapQuant, Low-Discrepancy Dither and Quantizing Recurrent Language Models. Training analogues were listing-only.
```