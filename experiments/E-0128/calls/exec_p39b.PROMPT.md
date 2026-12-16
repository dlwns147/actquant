# E-0128 p39b — run p39 now on free GPUs, collect p37 leftovers, run p33acc
GPUs: gs15 GPUs 1, 2, 5, 7 are free (check < 100 MiB at each start); never 0, 4 (p34), 3, 6. Executor: sonnet. Budget <= 6 GPU-h. Update results/probes/p39.md (Korean, paired SE), p37.md (C/D/B sections), p33.md step 4; report.md sections; jobs lines (launch with eta, end "status":"done").
Contrast: as in exec_p39.PROMPT.md (p39) and exec_p33.PROMPT.md step 4 (p33acc).
Already measured: exec_p39 prepared code/p39_div.py, code/ana_p39.py and a GPU-5 chain behind p37 that is NOT running now (no p39/p37 process on gs15 at 13:2x); p37 C/D W4 stride-128 done, its W16 runs and B2 teacher dumps status unknown; p33acc.sh prepared (KV score test, ~1.1 GPU-h), never run.
Plan: one call. Step 1 decides whether DG82 > DW82 is reproducible (gates further cause work); steps 2-3 finish open facts.
Do:
1. p39: launch the three fresh-seed (6-9) 480-row jobs DG82, DW82, D82 AT THE SAME TIME on GPUs 1, 2, 5, and the exact reruns (DW82 s0-1 240-row, DG82 s4-5 as one 240-row job) on GPU 7 back-to-back. When done run p39_div.py and ana_p39.py; write p39.md per exec_p39.PROMPT.md.
2. p37: check whether p37/CD_all.md and p37/B2.md exist on gs15; if the W16 / B2 parts never ran, run them on the first GPU freed in step 1; refresh p37.md sections C, D, B.
3. p33acc: run code/p33acc.sh on the next free GPU (after step 1 jobs); paired accuracy of the two KV plans at fixed DG82 state; refresh p33.md step 4.
