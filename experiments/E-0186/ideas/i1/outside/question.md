# E-0186

Question: Is the E-0185 read-direction mechanism specific to GatedDeltaNet? On small Mamba-2 hybrids (Nemotron-Nano-9B-v2, Falcon-H1-7B) with the same simplified harness as a Qwen3.5-4B GDN reference (bf16 model, per-head RTN state fake-quant every token): how concentrated are future reads (rank for 80 % read energy), what share of per-write residual energy is read, and does removing the oracle future-read component vs equal-energy random recover forced-window KL?
Goal sentence: Build our own theory-grounded per-head state width cost model that beats published state methods at equal measured memory

## Scored results
(none yet)
