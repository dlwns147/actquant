# E-0186 (lab investigation)
- Question: Is the E-0185 read-direction mechanism specific to GatedDeltaNet? On small Mamba-2 hybrids (Nemotron-Nano-9B-v2, Falcon-H1-7B) with the same simplified harness as a Qwen3.5-4B GDN reference (bf16 model, per-head RTN state fake-quant every token): how concentrated are future reads (rank for 80 % read energy), what share of per-write residual energy is read, and does removing the oracle future-read component vs equal-energy random recover forced-window KL?
- Goal line: Build our own theory-grounded per-head state width cost model that beats published state methods at equal measured memory
- Budget: 8 GPU-h
- Opened: 2026-12-21 22:20

## Notebook
- 2026-12-21 22:20 ideas i1 started, blind, input only: decision=Codex astra, design=Claude Opus, outside=Claude Fable -> experiments/E-0186/ideas/i1/<angle>/answer.md; note what you take, set aside and why
- 2026-12-21 22:20 review v1 started on plan.md (Codex astra low)
