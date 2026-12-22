# Question
step6d.md AMENDED + Added (frozen): M0 on 24 calibration histories, /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/out/replay_m0/*.npz, scorer code/score187d0.py, results/m0_cal.json. Is the churn / increment split usable, is LAZY dead as a construction, and WHY do the held-grid layouts lose (saturation, spacing growth, which heads)? Recompute; name the strongest rival reading.

# Runs
- E-0187-r60 (done, launched 2026-12-22T22:48:42): step 6d M0 full, shard 0 of 2 (12 histories)
  log: experiments/E-0187/runs/r60/log.txt
  cmd: env PART=RTXPro6000 bash experiments/E-0187/code/sjobcmd187.sh m0_0 'C=/SSD/actquant_rloop/work/rloop/experiments/E-0187/code; python -u $C/replay187d.py --jobs specs/replay_m0_0.txt --only rec_cal_ --outdir out/replay_m0 > logs/m0_cal_0.log 2>&1'
- E-0187-r61 (done, launched 2026-12-22T22:48:43): step 6d M0 full, shard 1 of 2 (12 histories)
  log: experiments/E-0187/runs/r61/log.txt
  cmd: env PART=RTXPro6000 bash experiments/E-0187/code/sjobcmd187.sh m0_1 'C=/SSD/actquant_rloop/work/rloop/experiments/E-0187/code; python -u $C/replay187d.py --jobs specs/replay_m0_1.txt --only rec_cal_ --outdir out/replay_m0 > logs/m0_cal_1.log 2>&1'
