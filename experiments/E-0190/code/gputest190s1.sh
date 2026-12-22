#!/bin/bash
# gputest190s1.sh: GPU tests of the stage-1 kernel, then the engine smoke (cwd /SSD/actquant_rloop/E-0190, started by sjobcmd190.sh). Pass: "ALL PASS" (K1-K6, R1, T1), then "SMOKE PASS".
set -u; cd /SSD/actquant_rloop/E-0190; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; B=out/basis_all
python -u $C/test190s1.py gpu --table $B/rsr_table_all.npz --basis $B/basis_all.npz --rec /SSD/actquant_rloop/E-0187/out/rec/rec_cal_00.jsonl.rec_c000T_R0.pt > logs/s1_test_gpu.log 2>&1; rc=$?; grep -a "^ok\|^FAIL\|time per\|PASS\|FAILED\|Error" logs/s1_test_gpu.log; [ $rc = 0 ] || { tail -20 logs/s1_test_gpu.log; exit 1; }
bash $C/run190s1.sh smoke
