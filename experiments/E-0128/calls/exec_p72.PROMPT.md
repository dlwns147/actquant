# E-0128 p72 — Score the state plans on the MATH generations we already have (teacher-forced), not on WikiText
User (12-17 18:4x, G-63): "생성한 거나 topk 로짓정도만 저장하게 하면 안됨? 만들어 놓은 토큰을 분석하든지 하면 되지 않나?"
Why: p71 partial - whole-plan WikiText JSD at stride 16 (prefill 1536 in one chunk, 512 scored in 16-token chunks) ranks
H7 4.93e-3 < DB7 5.61e-3, but MATH p12 dev accuracy (K3, seeds 6-9) is H7 37.9 < DB7 46.7 < HG7 53.5 (4.45 bits/value).
The proxy does not see what breaks during long MATH generation. The accuracy runs already saved every generation:
gs15 aqrl_main /SSD/actquant_rloop/E-0132/acc52/<TAG>_pm.jsonl, field gen_ids (+ prompt via items, prompt_len, idx, seed).
Executor: sonnet. Budget <= 4 GPU-h. Rules: JSD only; no stride 1 (use 16); never a quantized base; no head groups (G-62);
report state budgets in bits/value (7.00 MB = 4.45 bits). Lanes: gs15 GPUs with < 100 MiB twice 40 s apart; never 3, 6.
p71 (GPUs 0, 1) ends ~19:15 KST; p70 accuracy holds 4, 5, 7; DB7s14 holds 2. Profile first; state the grid wall-clock.
Task:
 1. Token set: per item, prompt + a reference generation. Reference = the run with unquantized (fp32) state, same W4 + K3
    KV, if one exists in acc52 (look for a fp32-state / F-mode / U8 tag); else use the generations of each plan pair
    (H7 and DB7 seeds 6-9) and score every plan on both sets. Say which you used.
 2. Teacher-forced forward over the full sequence (prompt prefill in one chunk, then the generation in 16-token chunks
    through the real fake-quant state path with PW, as in the p69 fp32 harness strided128_p69f.py), for: reference
    (state unquantized), H7, DB7, HG7, H9, DB9. Per-token JSD(reference, plan). Subsample items/positions if needed
    to fit the budget (say how), but cover the full generation length, up to 16,384.
 3. Report: mean JSD per plan, and JSD by generation position bins (0-512, 512-2K, 2-8K, 8-16K); top-1 flip rate; does the
    order match accuracy (H7 worst at 4.45 bits)? Where in the generation does H7 separate from DB7, and which layers'
    heads drive it (per-layer ablation on the worst bin only if cheap).
 4. Also save, for future runs, a top-k logit (k=5) dump option for the accuracy harness if it is a small change - do
    not edit running jobs' files; copy the script.
Write results/probes/p72.md (Korean) + report.md p72 section; answer first, the numbers, then what this means for the
cost proxy (e.g. price head costs on MATH generations at decode cadence).
