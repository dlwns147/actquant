Basis: retry exec_p1.PROMPT.md
Failed because: nothing failed; unknown: p1-p3 did their parts (carry pair dropped by its gate, 128-token path ready, manifests ready, selectors running) and this call is the remaining part; changed: the operations only (lock and scoring), the fixed text is the same.
Executor: sonnet.
Resources: gpus gs15:3; writes 25 GB to /SSD/actquant_rloop/E-0169, free 347 GB (df -h /SSD); gpu_h 24 of 64; shares E-0169-p2-chunk-queue: this call uses GPU 3 only after that queue is empty and the GPU shows < 100 MiB

**This call (p4) = lock, then score.** Read first: results/probes/path.md (chunk path), p1.md (carry dropped: 44.6 % < 50 %; arms B1 and B1c are not scored), p2.md (selectors), p3.md (`## Continue`: audit, mkqueue169, queue_score169, collect169, analysis169).
Arms: G7, DB7, SHAM (E-0168 A1sham), RS (E-0168 B1), A1 (the plan the conditional selector picks), A1c = HX1017 (picked by the control selector, results/lock/select_ctl.json). If A1's pick equals A1c or another arm, score that plan once, report the two roles as the same rows, and do not replace it by anything.
Work now, while the last selector runs finish (16 `a1_*` runs, about 04:10 local; files /SSD/actquant_rloop/E-0169/p2/out/a1_<cand>_s{1,2}.jsonl, 512 rows each; log p2/jobs_remote.jsonl):
 1. Re-run the freshness audit over everything written since (must print all_fresh true).
 2. Serving script and env for the scoring queue on the 128-token path for every arm (MATH, ZebraLogic, RULER-hard). path.md says RULER prompts of 32K were not tested on it: test one non-verdict RULER prompt of each length cell with G7 and DB7 (peak memory, row complete) and fix batch settings if needed. One non-verdict item per task for each of G7, DB7, SHAM, RS, HX1017 through launcher and scorer.
 3. Eq. 8 values and byte ledger for HX1017 and every possible pick (a, b, c, d), so that the forecast frame can be frozen as soon as the pick is known.
Then:
 4. When all 16 a1 runs are done: `python3 code/select169.py a1` (frozen rule results/lock/p2_rule169.json; a tie goes to the lower Eq. 8). Write the pick, its table and the control's to p4.md.
 5. Lock: plans, code, serving line, manifests, seeds 162001 / 162002 + idx, forecasts, analysis169.py with its contrasts reduced to the arms that exist (state the critical value used), sha256 in results/lock/LOCK169.sha256.json, before any verdict row exists.
 6. Projection: arms x 2,952 generations x 0.00090 GPU-h + RULER; all attempts of E-0169 so far count (add up jobs.jsonl and gs15 p2/jobs_remote.jsonl) against 64 GPU-h. Over the cap -> stop before launch and report.
 7. Launch the queue (p3's order in rounds, so that the arms stay equally complete) with one worker per GPU on 0, 1, 3, 4, 5, 6, 7, and 2 when E-0170 p1 has released it; each only when it shows < 100 MiB. Never two workers on one GPU (six runs were lost that way in p2). Resume by item id; a shard that fails is rerun once after its cause is written down.
 8. Read no accuracy. Check after 10 minutes that rows arrive for the first arms; then write p4.md with run ids, eta, the exact analysis command and `status: launched`, and end. The DB7 rows also serve E-0170 (dithered codec, its own lock): never open them.
GPU for tests until the selectors end: GPU 3 once its last selector run ends and the queue is empty, or the first selector GPU that stays free because the queue is empty (about 03:30); CPU work first.

**Where.** gs15, container aqrl_main: `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. Your own folder /SSD/actquant_rloop/E-0169/p4; never edit p1, p2, p3 or another experiment's folder: copy.

**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; print no environment variables; kill only exact PIDs you started. Never shorten a generation. Delete nothing you did not create. Poll in the foreground (each command at most 10 minutes). Append launched / eta / end lines (with `status`) to experiments/E-0169/jobs.jsonl. Do not commit. Nothing heavy on the login node.
**Report.** results/probes/p4.md (English, answer first) and a section `## p4` in report.md.
