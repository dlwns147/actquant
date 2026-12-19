# E-0172 p1 — inputs of the 1220-0646-G_80 S1 trial that do not wait for the remedies
Plan step: user: "최적화만하지말고 다른것도 진행해 계속"
Method: unchanged — Eq. 8 DP (DB7) and the empty-history exit-rate selector of E-0169 p2 (experiments/E-0169/results/probes/p2.md), run on a new pool; the numbers are the selector arm of the S1 trial
Contribution: none — existing selectors and plans, measured as the trial's rivals
Basis: reading process/readings/E-0169-p5
Analysis: E-0169 p5: the empty-history selector picked HX1017 by 0.586 pp over runner-up d with no paired SE (process/readings/E-0169-p5/reading.md); HX1017 then beat DB7 by +14.1 / +9.8 pp. The plan's S1 needs, before the remedies arrive: fresh unread manifests, a fresh common pool of complete byte-neutral plans incl. DB7 and HX1017, and the empty-history selector's pick on that pool with paired uncertainty, on calibration prompts disjoint from every benchmark and from E-0169's 512 prompts.
Derivation: none — inputs and an existing selector
Stop if: any manifest fails the freshness audit against every item file of E-0132..E-0172, or a pool plan's state bytes differ from 6,998,368 B by more than 1 KB, or the selector's paired SE cannot separate the top two (report the SE; do not pick by noise: tie rule = lower Eq. 8, frozen before the run)
Preflight: first stage — one calibration prompt per pool plan through E-0169's selector launcher on gs15 to a scored exit flag, then the full run
Resources: gpus gs15:1,2,3,4,5,6,7; writes 60 GB to /SSD/actquant_rloop/E-0172, free 339 GB (df -h /SSD on gs15); gpu_h 30 of 64
Where: gs15 GPUs 1-7 inside aqrl_main (GPU 0 belongs to E-0171: never touch it); one worker per GPU, release lines at the end in experiments/E-0172/jobs.jsonl. Copy code from E-0169 (never edit E-0163..E-0171 folders).

Work:
1. Fresh manifests as E-0169 p3 did (same audit code, new seeds): MATH 930 unused A0-screened items with the E-0168 length-bin mix, ZebraLogic 546 freshly generated unique puzzles with the same grid mix. No long-input set (user G-99). Freshness audit must print all_fresh true; sha256 into results/lock/.
2. Pool: at least 16 complete byte-neutral plans at 6,998,368 B: DB7, HX1017, G7, the E-0169 candidates a-d, RS, SHAM, plus new plans drawn as E-0159 drew plans159 (same generator, new seed) to reach the count; Eq. 8 of each (calib152 table as E-0169 p4) and its byte ledger.
3. Calibration prompts: 512 new DeepScaleR prompts disjoint from E-0169's prompts512 and every benchmark (same overlap filter as mkpool169).
4. Run the empty-history selector (E-0169 p2 control rule, two seeds 172001/172002) on every pool plan; report per plan the missing-exit share, per-seed values, paired SE against DB7 and against the runner-up; freeze the pick and the full ranking in results/lock/select172.json BEFORE any benchmark row exists. Score no benchmark item.
5. results/probes/p1.md (Answer first; tables; commands), run lines in jobs.jsonl, `status: done`.
