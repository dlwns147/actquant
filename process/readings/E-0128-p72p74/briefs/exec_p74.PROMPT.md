# E-0128 p74 — State cost measurement with the deployed PW codec (the cost harness never ran PW)
PI finding (12-17 19:0x, user asked "PW 다 갔다쓰고잇나?"): code69/strided128_p69(f).py runs every scored chunk as a PREFILL
chunk: fq125 apply_prefill (GGA, PW queue emptied) after each chunk; the PW decode kernel (MODE 1) only runs for 1-token
rows. So p65 / p69 / p71 / p72 / p73 costs are measured WITHOUT PW and with 4-32 roundings per window, while the MATH
accuracy runs (code52/run131.py, E125_FQ=1) round O every decode token with the 8-entry FP8 PW queue. Candidate cause of
H7's failure (mid layers 12-17 priced 4-13x too cheap vs p65, see process/observations.md 18:5x).
Executor: sonnet. Budget <= 6 GPU-h. Rules: no stride 1 (user, G-44/G-51) - keep chunks of 16; JSD only; never a quantized
base; no head groups; bits/value. Lanes: gs15 GPUs < 100 MiB twice 40 s apart (now 4, 5, 7 free; never 3, 6).
Setup checks in ONE smoke before any grid: ref vs ref = 0; cast-only ~ 0; widths monotone > 2 SE; s/cell profiled and the
grid wall-clock stated; and a NEW check: on 2 windows, your chunked path's carried state at each chunk boundary equals the
token-by-token deployed path (fused decode kernel MODE 1, PW queue) to fp32 tolerance.
Task:
 1. Deployment-exact chunked path: decode the scored region in 16-token chunks; outputs inside a chunk may use the chunk
    kernel, but the state carried across the chunk boundary must be exactly what 16 deployed decode steps produce (O
    re-rounded every token with GGA after the queue shift, 8-entry FP8 queue of (beta k, v)), computed from the 16 per-token
    (k, v, beta, g). Say what differs from deployment inside a chunk.
 2. With it, single-head costs (fp32, W4, unquantized other state, K3 on and off - one factor each) for 4 heads x 4 layer
    bands (0-5, 6-11, 12-17, 18-23), widths {2,3,4}, 32 windows; compare with p69 (stride 128, no PW) and p71 stride 16
    (no PW): does PW + per-token rounding reproduce the band pattern (layers 12-17 up vs 0-5)?
 3. Whole-plan JSD of H7, DB7, HG7, H9, DB9 with the new path: does it order H7 < DB7 < HG7 (accuracy 37.9 / 46.7 / 53.5)?
 4. If 2 and 3 say yes: full head grid (768 heads, widths {2,3,4,6}, 2-bit first, then the rest only for heads with a
    measurable 2-bit cost), head DP at 4.45 and 5.78 bits/value; accuracy MATH p12 dev K3 seeds 6-9 vs DB7 / DB9.
Write results/probes/p74.md (Korean) + report.md p74 section; answer first, differs/same per comparison.

## Continuation (PI, 12-17 19:2x)
Your first call built code74 (replay_chunk, strided128_p74.py, p74f.sh, cmp74.py, chain74s.sh) and started the poller
chain74s.sh in aqrl_main; it had not found a GPU. GPU 7 is free now (p72 holds 0/1/5-ish, p73 accuracy holds 2/4).
Read your own answer in calls/exec_p74_try*.jsonl and the memory note p74-replay-harness.md first; do not rebuild.
To wait, use a background Bash `until` loop (run_in_background) on p74/smoke results, never a foreground sleep.
Then do steps 1-5 of your own "Next steps". New context from p71 (results/probes/p71.md): wrong MATH answers are 94-96%
16,384-token cap hits (wandering, not exact loops); cap rate H7 0.598 > DB7 0.508 > HG7 0.435 matches the accuracy order;
WikiText stride-16 whole JSD orders HG7 4.13 < H7 4.93 < DB7 5.61 (e-3) - DB7/H7 reversed. So the whole-plan check in
task 3 must say whether the replay path fixes the DB7/H7 order.

## Continuation 2 (PI, 12-17 19:4x)
Do your Next steps 1-2 (1-chunk injection compare to separate a replay bug from rounding chaos; A0 in its own process;
cell smoke with wall-clock). New: p73 found the deployed K3 KV must be ON when pricing state (layers 0-11 costs shrink with
KV on). When the replay path passes, the whole-plan check (task 3) runs with K3 on (code/p73/strided128_p73.py shows the KV
install) as well as off. Background waits are rejected by the hook: poll with short foreground checks instead. Commit.
