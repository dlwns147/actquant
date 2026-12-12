# Executor: E-0098 exec_17 (stock vLLM + fake-quant KV and recurrent state: the research workhorse, D-088)
Executor: opus — new code (vLLM model / attention / mamba-cache hooks) whose correctness a codec-oracle test must certify

You build, validate and measure one runner, then stop. The PI reads only "## exec_17" in experiments/E-0098/report.md. Project root
/login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: no background waits; foreground waits <= 10 min each; ~45 min in all;
detach longer runs and hand over. Deadline set by the user: a working fast runner by 12-13 02:30.

## Goal (user 12-13 00:4x, D-088)
Run Qwen3.5-4B (W4 awqclipstd weights: the same dequantized bf16 weights the packed engine's w4c path uses; find how lib97.load builds
them and export a bf16 checkpoint vLLM can load, or load W4 via vLLM if it supports the format) in stock vLLM at serving-engine throughput,
with FAKE quantization that reproduces the packed engine's values:
- KV: KIVI g128 + Hadamard as in E-0098 score98.py / engine98j (K per channel, groups of 128 tokens; V per token, groups of 128 channels;
  recent tokens bf16 until their group completes; 2 / 3 / 4 bit). In vLLM: quantize-dequantize the K / V written into the paged cache,
  re-writing a K group of 128 tokens when it completes (the bf16 residual window stays exact).
- Recurrent state (GDN layers): after each decode step (and at prefill end) replace the state by codec(state) for S2_GGA_PW (= E-0100
  S5, incl. its pure-write window semantics), S3_GGA44, BF16; use the codec code in experiments/E-0098/code (statecodecs / state98f /
  exec_15's state98k) so values match the packed engine's stored codes (oracle check on 2 items).
- Arms: R (KV4), K (KV3), K2 (KV2), S5, K3S5, K2S5, A0 (bf16 KV + fp32 state) as E-0100 arms100.py; sampler and per-item seeds as E-0100
  (if vLLM's sampler cannot reproduce them exactly, use vLLM's seeded sampling with the same temperature / top-p / top-k and say so).
## Rules
- vLLM venv: exec_16 is installing it at gs15 /SSD/actquant_rloop/venvs/vllm (uv); reuse it, or install your own copy next to it; no system
  changes. gs15: ssh -F ~/.ssh/origin.conf gs02-gs15, docker exec aqrl_main; GPUs with < 1 GiB used only (exec_15 / exec_16 run there too;
  GPU 3 is another user's). Write code under experiments/E-0098/code (vllm98*.py) and push it to gs15.
- Validation: (a) codec oracle: fake-quantized K / V / state values == the packed engine's dequantized values on 2 items (KV2, S5);
  (b) MATH short200 accuracy per arm vs the packed engine98j rows already on gs15 (/SSD/actquant_rloop/E-0100/raw98j: R / K / K2 complete,
  S5 / K2S5 partial), paired, within noise (report the interval); cap 16,384.
- Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
## Report "## exec_17"
tok/s per GPU per arm on the short200 + e90 MATH workload (cap 16,384), wall time, validation table, how to run (one command per arm and
item set), what does not match and why.
