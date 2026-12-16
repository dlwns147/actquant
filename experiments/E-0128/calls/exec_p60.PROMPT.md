# E-0128 p60 — Uniform state 8 / 16 bit vs original (fp32) state: where is the state width ceiling?
User (12-17 02:0x): "state 상한 비트를 정하고 싶은데 8 16 uniform state 가 원본 state 랑 차이가 얼마나는지". Executor: sonnet.
Budget <= 12 GPU-h. Write results/probes/p60.md (Korean, paired SE) + report.md p60 section; jobs lines (launch with
eta, end_file). Executors cannot wait: build, smoke, launch detached waiters, end; the PI relaunches you.
Decision it serves: the top of the state width menu (DEC-1216-l capped it at 8; p54 showed some heads need 6-8 bit).
If uniform S8 = fp32 within noise, 8 is a sufficient ceiling; if S8 < fp32 but S16 = fp32, 16 belongs in the menu.
Contrast (one factor: state width, all heads the same): arms
  F32: fp32 state (no state quantization)   — existing MODE F path (KIVI static + fp32 state) but with K3 KV
  U16: every state head 16 bit, GGA+PW codec as deployed (PW-S8 queue on, pivots as in the DP plans)
  U8 : every state head 8 bit, same codec
  U6 : every state head 6 bit, same codec (one step below, to see the slope)
Same for all arms: W4 AWQ weights, K3 KV (KIVI g128, the KV used by every E-0128 state contest), MATH p12 dev
fresh120_p12 items, cap 16,384, p52 pipeline (code/p52acc.sh, code52 incl. 3-bit fq125; add a MODE or a plan file for
uniform widths; check that fq125 supports width 16; if not, say so and run U16 as the widest supported width),
seeds 6-9 AND 10-13 (8 seeds; two 480-row jobs per arm so the pairing stays inside matched jobs).
Check first whether F32 with K3 KV and seeds 6-9 already exists in E-0132/acc12 or acc52 (e.g. an S-fp32 / K3-fp32 arm
of p4 / p12): reuse only if same pipeline, items, cap, seeds; say which.
Report: per arm accuracy, paired U16-F32, U8-F32, U6-F32, U8-U16 (+SE, each line "differs: state width; same: ..."),
cap-hit, mean n_gen, measured state bytes and mean peak MB. Verdict for the ceiling.
GPUs: gs15 free GPUs (< 100 MiB twice 40 s apart; never 3, 6; p58 jobs hold 1, 2, 4, 7 until ~03:10) and shared Slurm
pools (RTXPro6000, A100/H200; model path inside Slurm containers /SSD/huggingface/Qwen/Qwen3.5-4B; check the W4
weights path the same way). Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN.
