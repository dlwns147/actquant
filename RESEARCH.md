# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 13:00 KST

## Now
- Method in use: kit 174f709 (methods.md backfill; Q-011 parks C-0139/0140); site gs15-nas (container 163f1ef530de, Cursor session; /SSD/actquant -> /SSD/actquant_rloop/work
  symlink = same checkout). Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh.
- User 12-09: CHARTER §1 main topic = hybrid W/KV (T-4 first); Transformer = a score reflecting what drives each benchmark
  (T-1, benchmark-free dropped); hybrid baselines = related work (not knapsack / grid); dev model Qwen3.5-2B in
  /SSD/huggingface (D-051); replies in Korean (D-050); GPU / result checks <= 30 min (D-049). 
- Runs (11:02): GPUs 0,1,3,4,6 idle: today's 9 PI/scout candidates after C-0151 all rejected (confounded designs; data proxies); (d) hybrid scout batch 261209-1059-hybrid-reason-THsu (SSM, reasoning collapse, bit allocation) running. E-0064 RUNNING since 11:00 on GPUs 2/5/7 (12 jobs E-0064-full-{4B,2B}-{rtn8,weyl8,ef8,ef62,pace48,fp}, code 8da834d2, ETA ~12:20; 5 launch checks, last 3 parser-only edge cases at 0 real frequency -> Q-012) -> finalize.sh -> score -> blind audit. PI-T1a rejected by both gates (data proxy excluded by user 12-09; cost; G-0005). T-1 batch aGro 0 adopted (K1 split, Claude reason wins) -> GPUs 0,1,3,4,6.
- D-052: never wait for the user; Q-009 / Q-010 closed by the PI (decisions.jsonl).
  Kit issues to send when issue.py works: process/kit_issues_pending.md.
- E-0064 (C-0151): review_1 (6 acc, hw rejected: D-040), review_2 (3), review_3 (2) accepted + review_4 (adoption moved out) -> rev 4; review_5 ok -> LOCKED 09:56; exec_1 (opus, pid 178369) builds scorer/aggregate/loader + smoke on GPUs 2/5/7, stops at ready -> lock -> launch. PI-3r rejected (kstk; next form = prefill-vs-decode time split); T-1 batch NhL4: 0 adopted (K1 Claude incremental, K2 rejected); T-1 waits on E-0062 ground truth.
- Today's batches: prGv 1 (C-0147), 3t3O 0, leV0 0, 3Ra8 0, Gw3u 1 (C-0148), g9yk 0, Je6r 0, 0y0e 1 (C-0149), pi-Tw6v 0, jBs9 0, kyJB 1 (C-0150), ka85 0, ie6c 0, yvoF 0 (dry x3: Q-010), FwXU 1 (C-0151), lus3 0, 0vRt 0, kstk 0, NhL4 0.
- Goal: a frozen search metric (per-benchmark mechanism) / method for W + KV + ThinK-pruning allocation whose locked picks beat
  knapsack AND grid at equal memory on fresh items (CHARTER §1, §7). Budget 1500 GPU-h (112.5 measured), 64 / exp.
- Theses: T-1 what a search metric must measure per benchmark; T-2 why a structured allocation beats search at equal
  memory; T-3 do axis couplings / length reorder allocations; T-4 (proposed) hybrid / linear models.
- Claims: C-0073 supported (E-0021: archived grid overspends its caps); C-0142 supported (E-0042). Comparator state:
  grid vs knapsack tie at 5.155 / 5.762 (E-0023). Uniform draws never reach the knapsack (E-0022, kill of C-0038).

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0062 done (audit pass): within-cap J rho -0.25..0.39 per task (pooled 0.6-0.8 is the cap effect); memory bytes > J in 10/12; only 10-37% of within-cap pairs separable at 100 items.
- E-0061 done (audit pass, descriptive): 2B standard W4/KV3 ~ref; W3 and KV2 keep retrieval, collapse GSM8K; AWQ+GPTQ >> RTN.
- E-0055 HOLD (audit pass): knapsack ICL edge (+41 q, TREC) not a constant label shift (corrections remove 5-12%); C-0147 parked.
- 12-09 · E-0057 KILL (audit pass): <= 4-bit state writeback -> 96-100% malformed answers, not wrong records; C-0145 refuted (G-0169).
- 12-09 · E-0060 done (audit pass): A100 vs gs15 end-to-end, 3/16 cells > 2 pp, 2-10% items flip -> ground truth re-measured on gs15 (E-0062).
- 12-09 · E-0054 done (audit_2 pass): HybridQuant reproduces on 4B; joint KV4/S8+EF 4B 0.615 / 2B 0.320; PACE not reproduced (+4.3%).
- 12-09 · E-0058 KILL (audit pass): producer-weight vs stored-K contrast untestable on 2B (event-limited); K8 rescues 15/19 at 32K vs producer rows 11; C-0149 parked.
- 12-09 · E-0059 done (feasibility C-0150): spike writers recover -0.10 / 0.16 vs output-Fisher 0.86 / 0.58 (layers 0-3) at +4.7% bytes; C-0150 stays parked.
- 12-09 · E-0051 PASS (audit pass): packed = fake on J (chunked path) and rankings for 20 configs; outputs churn 20-30% on json at equal accuracy.
- 12-09 · E-0056 HOLD (audit pass): 16 retrieval heads localize copy recovery (0.49 vs random 0.22) but weights tie cache (0.485 vs 0.471); C-0148 refuted.
- 12-09 · E-0044 KILL (audit_2 pass): targeted key-subspace restores recover <=26% of copy divergences; W_q/W_k restore > key-cache restore; C-0144 refuted.
- 12-09 · E-0038 KILL (audit pass): dependency-guided and matched search lock the same config (dep6), 0 pp; C-0134 refuted.
- 12-09 · E-0053 done (feasibility C-0147): pooled knapsack-vs-s0le +35 net at 5.762; no class pile-up beyond FP16's own.
- 12-09 · E-0049 KILL (audit pass): at equal stored bytes pivoted GGA loses to uniform (+0.0070 NLL); no-pivot GGA wins (-0.0086).
- 12-09 · CHARTER §1 main topic: hybrid W/KV (user); T-4 active. Kit -> 37609d5. E-0052 abandoned.
