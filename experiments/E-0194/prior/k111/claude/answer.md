```
VERDICT: GO. No published work prices state heads and KV heads together on the compressed plan's own re-sampled text. How much that gains over fixed-text pricing at the same cap is size unknown, so X vs G/N accuracy at an equal cap is the first measurement. The gap it could close: GGA+PW-S8 gets 69.83 against FP32 75.54 on 4B (2610.39931, note on file).

Steps: (1) price lowering one state or KV head; (2) price = KL to the original, or own-answer margin, on the plan's own samples; (3) re-sample under the current queue; (4) lower the head with the least loss per byte.

Closest works:
- LoopKV, https://arxiv.org/html/2611.04137 (2026-11; first 100K chars opened). §3.1: each option is applied to one cell "with every other cell kept exact", and "KL is measured on 16 of the model's own long generations". Exact knapsack DP. Shares steps 1, 2 and 4, but samples come from the exact model, prices are never re-measured (differs at step 3), KV only, no state.
- Kotlar blog, https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget (2026-10, opened). Chooses "the feasible transition with the lowest estimated increase per byte saved … and repeats" (step 4). But "This is teacher-forced evaluation" (differs at step 2), fixed single-head scores, 44M transformer, KV only.
- 2611.38968, https://arxiv.org/html/2611.38968 (2026-11, opened). §2: "uniform group quantization within each memory". §6.6: at a 6-bit state, "99.5% of generations hit the 4,096-token budget against 48.5% for bf16". Shares both memories; no per-head prices (differs at step 1).
- NVIDIA AutoQuant KV (2026-10, opened). Per-layer forward KL on cnn_dailymail against BF16, integer program, "Summed sensitivity is an estimate"; no re-pricing, no state.
- SelfQuant, 2611.40586 (2026-11; abstract only, HTML 404, PDF would not read). Iterative KL to BF16 on "the model's own reasoning traces"; weights only.

Ids:
2611.04137 part (2,3) | Kotlar part (2) | 2611.38968 part (1) | 2610.39931 part (2: fixed calibration, state only) | 2505.18610 part (1,2) | 2602.17698 part (3 done, for weights) | 2511.10004 part (3, ViT) | 2509.12019 part (2) | 2609.25916 part (2) | 2410.17170 part (2, weights) | 2612.40477 part (3) | 2509.08315 part (2) | 2510.08525 part (2: needs labels) | 2609.24322 part (answer-gap objective, retrieval) | 2611.12127 part (evidence for 2) | 2609.30950 part (1) | 2612.18060 part (4 online, no state) | 2603.08727 part | 2611.29497 part | Ha1JYBbjAn part (1, KV) | 2611.40586 part (2, weights) |
2612.23920, 2612.12939, 2612.29580, 2609.24298, 2609.38169, 2609.33759, 2611.28318, 2606.02011, 2510.01290, 2610.15629, 2611.40077, 2612.07603, 2610.05685, 2609.39185, 2610.16020, 2612.11997, rStation, 2307.05657, 2610.15139, acl.314, 2611.01864, 2612.01177, 2609.38866, 2611.37751, 2612.12635, 2612.11620, 2606.19558: different (no per-head priced queue).

Need is real. Anyone serving a Qwen3.5-style hybrid at W4 under a cap needs it. Today they use uniform grid widths (2611.38968), GGA+PW for the state, and PM-KVQ or AutoQuant-style KL tables for KV. 2611.12127 §9 (note only) says teacher-forced KL "ranked head groups differently from their closed-loop effect". Against that: 2606.19558 (note) found on-policy KL ρ = +0.00 near baseline, and 2611.28318 saw NLL gains turn into accuracy losses.

Strongest comparison: GGA+PW state DP, plus per-head KL-priced KV widths (LoopKV-style, profiled once on the exact model's own generations), at the same cap.

Settings that published work sets otherwise or shows to matter:
- Exact window: PM-KVQ also keeps the first token exact; 128 vs 256 is our choice.
- KV widths: PM-KVQ uses 16>8>4>2 (ours 4>3>2, inherited from the user).
- State codec: PW write queue (2610.39931) in every arm, inherited. 2611.38968 error feedback changes 6-bit GSM8K from .105 to .560 (left out).
- Items: selecting items the original ends biases finish rate. 2611.38968 §6.6 shows budget hits decide accuracy.
- Sampling: inherited, OPEN until read.
- Others (AWQ W4, ledger cap, metric): none found set otherwise.
```

I could read only the abstract of SelfQuant. I know ScaleBITS, AMQ, CASA, LampQ, 2611.12127 and 2606.19558 only from the notes on file.

Sources: [LoopKV](https://arxiv.org/html/2611.04137) · [Kotlar blog](https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget) · [2611.38968](https://arxiv.org/html/2611.38968) · [AutoQuant KV](https://nvidia.github.io/Model-Optimizer/announcements/20261008-autoquant-kv.html) · [SelfQuant](https://arxiv.org/abs/2611.40586)
