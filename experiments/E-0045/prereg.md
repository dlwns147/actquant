# E-0045 — Engineering: actquant image on torch 2.11 / CUDA 12.8 / transformers 5.26 and the KV-cache port

- Id: E-0045
- Type: engineering (D-018, D-019). No research claim; it decides whether later experiments may run on the new stack
  (RTXPro6000 + new models) and whether new-stack numbers are comparable with the archived old-stack baselines.
- Gap: actquant:260518 (torch 2.5.1+cu121, transformers 4.51.3) has no sm_120 kernels (RTXPro6000) and cannot load
  2026 models (qwen3_5, qwen4, gemma4, llama4 ... are only in transformers 5.x). actquant:261031pro (torch 2.7.1 on
  RTXPro6000, built 10-31 / fixed 11-21 by /login2-data/leesangjun/sbatch/actquant/build_pro_{image,fix}.sh) is a reference.
- Estimand: (1) image works per GPU type; (2) agreement of the ported KV path with the old stack on identical inputs.
- Code change: new
- Base: `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` (Docker Hub; CUDA 13 rejected: drivers 530-575 on part of the
  cluster) + `transformers==5.26.0` (+ the other requirements of search/ at versions that import under them; HQQ,
  accelerate, datasets, lm_eval as needed). Image tag `actquant:tf5-<yymmdd>`, saved to
  `/data-store1/leesangjun/images/actquant_tf5_<yymmdd>.tar`. Job wrapper: a NEW script
  `/login2-data/leesangjun/sbatch/actquant/tf5_job.sh` made from cpu_job.sh by changing only IMAGE_NAME / IMAGE_FILE_NAME
  (create it with sed; never print its contents: it may hold HF_TOKEN).
- Code location: develop in a copy of search/ at `/login2-data/leesangjun/SJ/actquant/search_tf5` (rsync search/
  excluding save/, data_local/, out/, csv/, prev/, paper/, __pycache__; symlink save -> ../search/save, read only).
  Layout by transformers version (D-020): the current 4.x modules stay byte-identical; the 5.x port lives beside
  them (e.g. `model/tf5/` for the per-architecture converters and cache classes) and one dispatch point
  (`model/replace.py` and the evaluator's model-build path) picks the path by `transformers.__version__`, so the
  same tree runs on both images. The original search/ is never edited by this experiment; merging is a later PI
  step after acceptance, when no job uses search/. Port order: Qwen3, Llama (Llama-3.1), then KIVICache /
  HQQCache / ThinK pruning / KV rotation as those two need them; mistral / qwen2 / gemma3 after.
- Units: (A) per GPU type in {RTXPro6000, L40S, RTX6000ADA, A6000, A100-80GB, H200}: one job; (B) 32 wikitext2
  windows (2,048 tokens, seed 0) + 16 gov_report windows (8,192 tokens, last 512 scored) + 32 synthetic json_kv
  lookups (16K, greedy 64 tokens) per configuration, configurations = FP16, s0le row 6 (archs.csv of
  save/awq_table/2611101700_Qwen3-8B_..._finals), knapsack row 7 (same file), two E-0022 band-uniform draws
  (band_5.155_01, band_5.762_00), on Qwen3-8B; FP16 + one KIVI 2-bit / ThinK-64 config on Llama-3.1-8B-Instruct.
- Recorded: per window / prompt: JSD to FP16, token-level log-prob of the top-1, greedy outputs and token counts,
  peak memory, seconds; per job: torch / transformers / CUDA versions, GPU name, driver, kernel build log.
- Sanity: FP16 old vs new stack on L40S agrees (below) before any compressed configuration is compared.
- Acceptance (all on the SAME GPU type, L40S, old image vs new image, identical inputs and seeds):
  - image: torch.cuda works and the KIVI CUDA kernels build and pass their unit test on every GPU type in (A)
    (a type that fails is listed with the error; RTXPro6000 must pass);
  - FP16: top-1 next-token agreement >= 99.5% over all scored tokens; mean |Δ log p(top-1)| <= 0.01;
  - compressed configs: |JSD_new - JSD_old| / JSD_old <= 2% on wikitext2 and gov_report for every configuration,
    and the ranking of the 4 Qwen3 configs by JSD identical; greedy json_kv outputs identical on >= 90% of prompts
    and exact-match accuracy within 1 prompt of 32;
  - RTXPro6000 vs L40S on the new stack: same tolerances (records whether RTXPro6000 numbers may be mixed with L40S).
  Failing a tolerance is not a stop: the report lists where and by how much; the PI decides comparability.
- Blackwell memory-efficient attention (D-028, revision 1, 12-08, before any GPU result): REQUIRED. On RTXPro6000
  (sm_120, no flash-attn package) every phase of the ported KIVI / ThinK path (prefill, stride / chunked prefill,
  fake-quant decode, packed GEMV decode) runs without materialising an L x L attention matrix: torch SDPA flash backend
  with is_causal where no mask is needed (batch 1, square causal), mem-efficient backend forced where a mask is needed
  (chunked / offset causal, padding, sink), FlexAttention or a custom kernel if those fail. The backend actually used
  per phase is logged. Acceptance: peak memory at 32K <= 1.15 x (2 x peak at 16K) on Qwen3-8B (linear growth), no
  math-backend call in any phase, and JSD / greedy outputs within the FP16 / compressed tolerances above against the
  FA2 path on L40S.
  Long-context check (D-029, revision 2): on one RTXPro6000 (96 GB) run prefill + 64-token greedy decode of the
  compressed configuration (KIVI 2-bit / ThinK, packed and fake-quant) at 16K, 32K, 64K and 128K tokens on
  Llama-3.1-8B-Instruct, and on Qwen3-8B up to the longest length its config supports (with its rope scaling);
  report peak memory, seconds and the backend per phase at every length; no OOM and no math backend at any length.
- Design review: before the port is coded, `results/design.md` (how each patched transformers 4.x hook maps to the
  5.26 attention interface / Cache (DynamicLayer) API, what changes numerically and why) goes to a Codex
  cross-review; after the port, the code diff goes to a Codex code review. Findings are fixed by executors.
- Budget: <= 24 GPU-h (cap 64); executor calls Opus / medium, <= $15 each.
- Where: Slurm only (D-016); image build on an RTXPro6000 node as build_pro_image.sh did, tests per (A).
- Actions: accepted -> site_notes.md gets the new image as an option (new models, RTXPro6000 in the GPU pool);
  comparability decided per the RTXPro6000 / old-stack rows. Not accepted -> new-stack numbers are only compared
  with new-stack baselines (baselines re-measured there).
