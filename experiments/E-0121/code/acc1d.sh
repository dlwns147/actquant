#!/bin/bash
# E-0121 p1d acceptance / direct-check jobs (run through job1d.sh; cwd /SSD/actquant_rloop/E-0121):
#  bugchk   : K3-S20@96 with the p1c rule + owner check abort (raises at the first live decode slot without a shadow row)
#  dead520  : K3-S20@96 with the dead-slot rule, ROWS 520 (reclaims; = the grid cell, out grid1d)
#  dead1200 : K3-S20@96 with the dead-slot rule, ROWS 1200 (never reclaims; reference for dead520, out acc1d/r1200)
#  e118     : PK-S20@128 seed 0 with E-0118 p2's engine settings (ROWS 400, no ROW0FIX / SKIPINIT, max-seqs 96, util 0.85) vs E-0118 pilot2/SPK_S20m128k0
export TRITON_CACHE_DIR=/tmp/triton
case $1 in
  bugchk)   OUTROOT=acc1d/bugchk S32_EXTRA="E121_S32_RECLAIM=p1c E121_S32_OWNERCHK=abort" bash code/grid121.sh K3:S20:96;;
  dead520)  OUTROOT=grid1d S32_EXTRA="E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1" bash code/grid121.sh K3:S20:96;;
  dead1200) OUTROOT=acc1d/r1200 S32_EXTRA="E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E118_S32_ROWS=1200" bash code/grid121.sh K3:S20:96;;
  e118)     mkdir -p acc1d/e118
            E118_S32_ROWS=400 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 python -u code/run121.py --kv PK --state S20 --s32 plans/plan_S20.pt --mb 128 \
              --items items/pilot118.json --k 0 --cap 16384 --max-seqs 96 --util 0.85 --out acc1d/e118 --tag PK-S20-e118 > acc1d/e118/run.log 2>&1
            echo "rc $?"; rm -rf acc1d/e118/e67_*;;
  e118b)    mkdir -p acc1d/e118b                                   # repeat of e118 (same settings) for the one differing row
            E118_S32_ROWS=400 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 python -u code/run121.py --kv PK --state S20 --s32 plans/plan_S20.pt --mb 128 \
              --items items/pilot118.json --k 0 --cap 16384 --max-seqs 96 --util 0.85 --out acc1d/e118b --tag PK-S20-e118 > acc1d/e118b/run.log 2>&1
            echo "rc $?"; rm -rf acc1d/e118b/e67_*;;
esac
