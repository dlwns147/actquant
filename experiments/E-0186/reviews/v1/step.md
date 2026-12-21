# E-0186 plan: does the read-direction mechanism generalise beyond GDN? (user 12-21 22:2x: "test other state models on something small")
Models (local, /data-store1/.../SSD/huggingface): Mamba-2 hybrids NVIDIA-Nemotron-3-Nano-4B-BF16 (size-matched to Qwen3.5-4B) and
granite-4.0-h-1b-base (small, fast); reference Qwen3.5-4B GDN in the SAME harness. Optional later: Kimi-Linear (KDA, 48B) only if cheap.
Harness (shared, simple, not the deployed engine): bf16 model, W unquantised, attention KV unquantised; recurrent state of every
Mamba-2 / GDN head fake-quantised after every token write (per-head RTN at 2 and 4 bit, group = row, as close as possible to PW-S8 scale
rule; no dither, no PW queue - a known deviation, stated). Teacher-forced 256-token windows from FP generations of fresh non-benchmark
math prompts (n = 24 histories per model, t_b = 1024).
Exp A (measurement): per head: rank of future-read subspace for 80 % read energy (Mamba-2: read vector C_t, state h in R^{N x P};
GDN: q, as E-0185), share of residual energy in it, residual read energy vs random, decay persistence (mean a_t).
Exp B (intervention, forced, paired in-job): arms R0 (quantised), EX (exact state), F (remove all residual), X (remove oracle future-read
component, rank fixed by Exp A), R (equal-energy random), Xw (equal-energy unread); KL(EX || arm) over the window. Prediction frozen
first: X recovers >= 50 % of F and X - R CI > 0 in each model; if not in Mamba-2, the mechanism is GDN-specific (state erase/delta rule).
Budget 8 GPU-h; gs14 L40S (share with E-0185) and Slurm L40S. No accuracy claims; this is a mechanism generality check.
