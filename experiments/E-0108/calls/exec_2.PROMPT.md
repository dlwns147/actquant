# Executor: E-0108 exec_2 (HELMET 16K / 32K on the vLLM fake-quant runner, 7 arms, ONE GPU; joint analysis)

You extend and run one preregistered measurement (experiments/E-0108/prereg.md), then stop. The PI reads only experiments/E-0108/report.md
(append "## exec_2"). Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each,
~35 min in all; detach the production chain and hand over its run id and expected end.

## Why (user 12-13 02:2x: "Helmet 이 더 어렵지 않나? helmet 으로 해봐")
exec_1's RULER-hard 8K-32K is saturated (all 7 arms within 0.011 of A0). Long input = HELMET judge-free instead: RAG (NQ, TriviaQA, HotpotQA,
PopQA; substring EM), re-rank (MS MARCO; NDCG@10), ICL (TREC coarse / fine, Banking77, Clinic150; accuracy), LongQA (InfBench QA rougeL,
InfBench MC accuracy) at 16K and 32K, items already built in experiments/E-0106/results/raw/items/he_*@{16k,32k}.json (gs15 copy under
/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items). Prompt rendering, decoding (greedy, item cap) and the official
scorer = experiments/E-0106/code (run106.py: NLGROUPS rag / icl / rerank render without the chat template as E-0099 helmet99 does;
common106.score) — reproduce exactly that in run108 / score108 (new arguments, keep RULER behaviour unchanged).
## Rules
- ONE GPU: gs15 GPU 0 only (D-090; GPUs 1, 2, 4-7 belong to the engine work, GPU 3 to another user). Run the 7 arms (A0 R K K2 S5 K3S5 K2S5)
  sequentially in one detached chain on GPU 0 (e.g. job108.sh in a loop), 16K cells first, then 32K.
- Smoke first: 2 items per cell x 2 arms (A0, K2S5) and the scorer gold / empty check per task; then production.
- Append launch / submitted / end lines to experiments/E-0108/jobs.jsonl. Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN,
  ~/.ssh, ~/.claude.
- joint108.py: add the HELMET bench (bins = 16K / 32K; per task and pooled; MS MARCO and InfBench MC flagged small-n) and run it on what
  has finished; write the per-arm wall time and the expected end of the chain.
