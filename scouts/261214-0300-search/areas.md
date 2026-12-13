# Batch 261214-0300-search — areas (facts only)

Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 awqclipstd fixed; 24 Gated DeltaNet + 8 attention layers), accuracy at equal measured runtime memory on long output (MATH / ZebraLogic, output cap 16,384) with no loss on long input.
User words (verbatim): D-094 "여러 메모리 상한에 맞춰 출력 토큰수가 늘어날때마다 kv, state 를 공동으로 최적화 하는 거에 대해 필요한 거나 gap hypothesis 를 세워서 프로세스를 진행하라니까?"; D-095 "kv state 세팅과 별개로 어떻게 특정 메모리 및 늘어나는 토큰 수에 맞춘 최적의 KV state 최적화 세팅을 탐색할건지에 대한 방법도 필요함 이에 대해서도 관련 최신 연구 반영해서 프로세스 밟아봐".
Scope: the SEARCH / OPTIMIZATION METHOD that chooses, for a per-sequence memory cap M and a growing output length t, the KV setting (per-layer / per-head / per-token width, group, retention, eviction) and the recurrent-state setting (per-head / per-layer codec or precision) over decode time. Not a new codec.

Areas and frontier rows:
1. Long-decode KV allocation search — frontier "W/KV dense" row 5 PM-KVQ (arXiv:2505.18610: integer programming of per-block bit widths + progressive 16->8->4->2 schedule), row 1 HqeKV (search with pruning), row 2 MultiAlloc (budget split across KV strategies). Open point: allocation chosen offline for one budget; no joint state term.
2. Recurrent-state precision allocation — frontier "hybrid" row 2 GGA + pure-write window (arXiv:2610.39931: gradient-guided per-head bit allocation at a fixed average bit, Qwen3.5-4B), row 1 joint KV + state quantization (arXiv:2611.38968: KV4 + state6 + error feedback; budget split per memory type stated, not searched). Open point: state allocation calibrated for one budget and short horizon.
3. Memory-budgeted decode with eviction + quantization — BreadthKV (arXiv:2610.05685: per-model, per-budget width calibration b, retained entries B_b = 160 + (B - 160) * 16 / (b + 0.5)), R-KV (arXiv:2505.24133). Open point: calibration per budget, no recurrent state.

Measured baseline record (ours; status in brackets):
- Strongest eligible recipe at one cap 144.83 MB / 16K output: PK (fp32 state + progressive KV 16->8->4->2, per-layer thresholds from the per-sequence reservation) and LS (KV3, fp32 state until the reservation binds, then GGA+PW): .603 / .607 on 1,086 MATH items x 3 seeds; static K3S5 .527, KV2 .430; unbudgeted A0 .963 on the same items [E-0111; locked over open reviews, treated as unreviewed, decisions Q-048].
- Cross-fit per-item oracle over {PK, LS, LSP, K3S5, K2}: -0.002 [-0.012, +0.010] vs PK; A0-length-quartile oracle -0.005 [-0.015, +0.017] [offline on E-0111 rows, 12-13].
- Residual damage: A0 vs PK by A0 output length <8K .972 / .876, 8-12K .961 / .691, 12-16K .946 / .471; losses are mostly unfinished traces at the 16K cap [E-0111].
- Static cells by cap (scored as if capped at L(M)): MATH best cell K2S5 <= 50 MB, K3S5 60-150 MB, KV4+fp32 >= 200 MB [E-0108, re-read 12-13]; static cells stop generating at L(M).
- Per-MB cost (state minus KV, points per MB): +0.84 at 4-8K, +1.64 at 8-16K, +1.12 at 16-32K (resolved), <4K +0.07 [-0.51, +0.46] [E-0100, audited hold].
- Byte facts: KV 2,048 b + 512 B per token over 8 attention layers (bf16 32,768); fp32 GDN state 50,331,648 B; conv 1,179,648 B; GGA+PW 9.09 MB (5.78 b), 10.5 MB (6.70 b), 12.0 MB (7.60 b) [E-0116 ledger, E-0109].
- Runner: vLLM 0.35 with KV / state fake quant, ~3.5K generated tok/s per arm per RTX PRO 6000 [E-0111].
