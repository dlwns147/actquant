#!/bin/bash
# run190w.sh STEP [SHARD/N]: E-0190 stage 5 (cwd /SSD/actquant_rloop/E-0190, env187.sh sourced, as run190f.sh). STEPS in order:
#   specs            CPU, no GPU: specs/recwl_cal.json, specs/replay_w.txt, specs/replay_wl.txt
#   test_gpu         test190w.py with the engine's codec fit
#   check            R only on the OLD E-0187 records (all 768 heads) against replay190's saved RSR-W rread; needs no new record. CHECK_N = histories (default 4)
#   rec TAG          TAG rec_cal_00 | rec_cal_01 | recwl_cal: record with z, x (engine job, L40S as E-0187's recorder)
#   live             HX replay against the engine's recorded output (2-bit first: read the by_width table). LIVE_N = histories (default 4)
#   smoke            1 history, layers 12,13 (64 heads), then a profile of the full chunk
#   run I/N          short set, shard I of N (N <= 4)
#   long I/N         long subset, shard I of N
#   gate             CPU
# GPU time (estimate, not measured for this code): record short 27 min (E-0187 rec_cal_00 1,032 s + rec_cal_01 617 s on L40S, same specs), long ~30 min (16 rows x 2,560 steps);
# replay short 24 x ~40 s = 16 min, long 8 x ~4 min = 32 min (replay190: 80 s per history at 19,968 states, replay190c: 12-14 s at 3,072; here 7,680, T 1,537 is 6 x); test / check / live / smoke ~12 min.
# Total ~2 GPU-h.
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/w out/wl out/rec190w logs results/gate190w
C=${C190:-/SSD/actquant_rloop/work/rloop/experiments/E-0190/code}; E=/SSD/actquant_rloop/E-0187; R=/SSD/actquant_rloop/E-0190
G=$R/out/rec190w/rec_cal_00.jsonl.gdnw.pt
JS="--jobs specs/replay_w.txt --root $R"; JL="--jobs specs/replay_wl.txt --root $R"
step=$1; shift
run() { log=$1; shift; "$@" > logs/$log.log 2>&1; rc=$?; tail -8 logs/$log.log; echo "$log rc $rc"; [ $rc = 0 ] || exit $rc; }
case $step in
specs) run w_specs python3 $C/mkspecs190w.py ;;
test_gpu) run w_test_gpu env TEST_DEV=cuda python -u $C/test190w.py ;;
check) rm -rf out/w_check; run w_check_run python -u $C/replay190w.py run --jobs $E/specs/replay_calho.txt --only rec_cal_ --root $E --basis out/basis --outdir out/w_check --R-only --max ${CHECK_N:-4}
  run w_check python -u $C/replay190w.py check --new out/w_check --old out/replay ;;
rec) TAG=$1; SP=$E/specs/$TAG.json; [ -f specs/$TAG.json ] && SP=$R/specs/$TAG.json
  export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E93_MF=$(python3 -c "import json;print(len(json.load(open('$SP'))['rows']))") E187R_ROWS=R0 E187R_SNAPH=$E/results/heads187r.json
  (cd $E && python -u $C/rec190w.py --spec $SP --out $R/out/rec190w/$TAG.jsonl --no-graph > $R/logs/w_rec_$TAG.log 2>&1) || { tail -30 logs/w_rec_$TAG.log; exit 1; }
  grep -a "rec187\]\|rec190w\|br187\] done" logs/w_rec_$TAG.log | tail -5 ;;
live) run w_live python -u $C/replay190w.py live $JS --weights $G --out results/live190w.json --max ${LIVE_N:-4} ;;
smoke) rm -rf out/w_smoke; run w_smoke python -u $C/replay190w.py run $JS --basis out/basis --weights $G --outdir out/w_smoke --max 1 --layers 12,13
  run w_profile python -u $C/replay190w.py run $JS --basis out/basis --weights $G --outdir out/w_prof --profile 20 ;;
run) run w_run_${1%/*} python -u $C/replay190w.py run $JS --basis out/basis --weights $G --outdir out/w --shard $1 ;;
long) run w_long_${1%/*} python -u $C/replay190w.py run $JL --basis out/basis --weights $G --outdir out/wl --shard $1 --chunk-layers 4 ;;
gate) X=/SSD/actquant_rloop/work/rloop/experiments; L=""; ls out/wl/*.npz > /dev/null 2>&1 && L="--long out/wl"
  run w_gate python -u $C/gate190w.py --runs out/w --db7 $X/E-0189/code/bits_DB7.npy --hx $X/E-0187/code/bits_HX1017.npy --outdir results/gate190w $L ;;
*) echo "unknown step $step"; exit 2 ;;
esac
