# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 13:00 KST

## Now
- Method in use: kit c0bcc00 (6598085: next batch prepared while a gate runs; preregs quote the gate shown / open; launch recheck after any fix; buffer = distinct first tests per idle lane; 5052e9a: live search via -c web_search; failed Codex calls fail loudly; a dry batch is not a stop — next batch same wake while a lane idles) + 48b2d8a (12-09 18:00: gate novelty check with live search; PARK must name one missing fact + its cheapest measurement; review probes; light launch checks only on code change; audits only where a decision rests; buffer count in Now before a scout batch) (methods.md backfill; Q-011 parks C-0139/0140); site gs15-nas (container 163f1ef530de, Cursor session; /SSD/actquant -> /SSD/actquant_rloop/work
  symlink = same checkout). Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh.
- User 12-09: CHARTER §1 main topic = hybrid W/KV (T-4 first); Transformer = a score reflecting what drives each benchmark
  (T-1, benchmark-free dropped); hybrid baselines = related work (not knapsack / grid); dev model Qwen3.5-2B in
  /SSD/huggingface (D-051); replies in Korean (D-050); GPU / result checks <= 30 min (D-049). 
- T-4 menu (user 19:55, 20:00): W {2,3,4} (W2 via AWQ asym+clip or AutoRound), KV {2,3,4}; state = per-head MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44} (E-0072: uniform 6-7 b collapses); allocation across heads decided by C-0157 / C-0158 evidence.
- Runs (20:15): E-0072 chains done -> exec_2 finalize; E-0074 dev run on GPUs 1,6,7 (~23:00); GPU 2 -> E-0075 when its code is ready;
- Runs (20:05): JWio K1 adopted as C-0157 -> E-0074 feasibility on GPUs 1,6,7 (exec_1 opus); PI-12r adopted as C-0158 -> E-0075 feasibility (exec_1 coding; GPU 2 after E-0072).
- Runs (17:55): FHO8 gated: K1 merged into C-0154 follow-up, K2/K3 rejected; GPUs 4,7 idle: buffer = 0 locked preregs + 2 adopted under test (C-0154 E-0070, C-0155 E-0072) vs 2 idle lanes -> scout batch t1-score-dAsX gave 0 adoptions (K1/K2 Codex reject, K3 Claude reject); PI-10 adopted as C-0156 -> E-0073 feasibility on GPUs 4,5 (exec_1 opus); PI-9 / PI-11 rejected; GPUs 1,6,7 idle (buffer: 0 locked + C-0154/C-0155/C-0156 under test vs 3 idle lanes) -> 3M8k: 0 adopted (K1 Claude incremental: rival gradient contains the KV path; K2 Codex reject); pS6X 0 adopted; PI-12 (analytic state-quant error model, user 19:40) in Codex gate; batch task-mech (math / agent / needle / retrieval) running in parallel; E-0068 only think-a1 left (GPU 0, ~19:30) -> finalize -> comparator table; T-4 method candidates C-0154 (E-0070) / C-0156 (E-0073) in tests; no other gated question (PI-9/PI-11 rejected; search-method racing family is graveyard G-0111/G-0117); GPU 2 -> E-0072 RUNNING (C-0155 feasibility; chains a, b2; ETA ~20:30) -> finalize; E-0067 chains all done -> exec_2 finalize; E-0070 RUNNING since 17:39 on GPU 3 (launch_3 ok; chains 4b, 2b; ~10 GPU-h) -> finalize -> score -> audit; E-0068 nothink lane was stuck on a zombie pid (fixed: relaunched on GPU 0 with think-a1); all GPUs busy. E-0067: chains g2 (HE+ step, GPU 2) and g3 (GPU 3) left -> exec_2 finalize + decision conditions (~16:30). E-0068: queued jobs spread to GPUs 2,5,6,7 (think-a1 waits for E-0067 g2 on GPU 2); ETA ~18:30 -> finalize -> T-4 comparator table -> next T-4 allocation prereg. C-0154: E-0069 feasibility done (tail exists; KV-only swap removes 0.66) -> E-0070 prereg locked rev 7 (7 reviews) -> exec_1 opus building, stop at ready -> launch check -> GPU 3; PI-8 rejected (progressive ties a perfect predictor), mQfg K1 adopted as C-0155 (PARK; feasibility after E-0067 Weyl result), K2/K3 rejected. Dense W+KV: CuA3 + PI-6 / PI-6r / PI-7 (PM-KVQ extensions, user 15:40) all rejected at the gate (incremental / unattributable); PM-KVQ kept as a comparator. Q-015: dense W+KV lane in parallel with T-4 (user 15:30).
- D-052: never wait for the user; Q-009 / Q-010 closed by the PI (decisions.jsonl).
  Kit issues to send when issue.py works: process/kit_issues_pending.md.
- E-0064 (C-0151) CLOSED 13:20 HOLD (audit_1 pass): 4B R=0.80 [0.63,1.01], cap rule fails; 2B R=0.13 under cap-dominated protocol. Errors = unfinished thinking at cap. ef62<rtn8; pace48~weyl8 at fewer bytes. C-0151 stays hypothesized.
- Today's batches: prGv 1 (C-0147), 3t3O 0, leV0 0, 3Ra8 0, Gw3u 1 (C-0148), g9yk 0, Je6r 0, 0y0e 1 (C-0149), pi-Tw6v 0, jBs9 0, kyJB 1 (C-0150), ka85 0, ie6c 0, yvoF 0 (dry x3: Q-010), FwXU 1 (C-0151), lus3 0, 0vRt 0, kstk 0, NhL4 0.
- Goal: a frozen search metric (per-benchmark mechanism) / method for W + KV + ThinK-pruning allocation whose locked picks beat
  knapsack AND grid at equal memory on fresh items (CHARTER §1, §7). Budget 1500 GPU-h (112.5 measured), 64 / exp.
- Theses: T-1 what a search metric must measure per benchmark; T-2 why a structured allocation beats search at equal
  memory; T-3 do axis couplings / length reorder allocations; T-4 (proposed) hybrid / linear models.
- Claims: C-0073 supported (E-0021: archived grid overspends its caps); C-0142 supported (E-0042). Comparator state:
  grid vs knapsack tie at 5.155 / 5.762 (E-0023). Uniform draws never reach the knapsack (E-0022, kill of C-0038).

## Queue
- E-0072 (C-0155 parked): uniform 6-7 b state collapses (rtn6 .05, weyl7 .39); anchored scale -> 0; mixed per-head 4.75-6.4 b reaches fp — head allocation > average width.
- (empty: every adopted claim is running or closed)

## Recent
- E-0067 feasibility (C-0153): conditions met at 8K; dev leans to recency rival (Weyl -.05, PW +.15 in short-tau heads); ~6 b buffered codecs reach FP.
- E-0066 done: thinking caps never get BF16 <=10% capped; non-thinking 1K is the protocol (Q-014), but KV2/S8 gaps vanish there and grow with generation length -> state/KV claims also read at 4B think 16K.
- E-0064 HOLD (audit pass): Weyl-8 recovers 80% of EF-8 on 4B but caps more; GDN state quant changes termination (unfinished thinking), not arithmetic; matched-byte EF < RTN; PACE48 ~ Weyl-8.
- E-0065 feasibility: KV2 Jensen bias = group-constant offset (7-15% of perturbation), corrections ~0 -> C-0152 parked; 2B GSM8K@4K cap-dominated.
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
