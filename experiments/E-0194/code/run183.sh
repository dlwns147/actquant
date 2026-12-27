#!/bin/bash
# run183.sh JOB.. (through gs14b.sh GPU run183.sh ..), inside the container: run181.sh for the state write of kern183.py
#  unit183        gpu183.py: bits (path, row gate), then speed -> 'gpu183 PASS'
#  n183_SPEC      SPEC (s179kj s179kp s179w ..) with kern183.py, every check on, then value by value against b/o180_SPEC.jsonl (old kernels, made by run181.sh; made here when missing) -> 'n183_SPEC PASS'
#  w183_N_SPEC    where a step's time goes, N slots, from step V179_PROF (1500); w183o_N_SPEC the same with the kernels before step 180; w183f_ / w183fo_ .. = x: speed, V179_STEPS (4000) steps
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1: start it through gs14b.sh"; exit 2; }; mkdir -p logs; nvidia-smi -L; bad=0
export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}; mkdir -p /tmp/triton_all
F=$(mktemp); sed -n '/^pt() /,/^chk() /p' $C/run179k.sh | sed -E 's#python -u \$C/refill179k.py#python -u $C/go183.py refill179k.py#; s#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' > $F; O=$A/E-0194/b; . $F; rm -f $F
declare -f run | grep -q go183.py && declare -f run | grep -q 'CACHE_DIR=/tmp/triton_all' || { echo "run179k.sh has changed"; exit 2; }; unset J157_CRC RF_MF RF_SAVE RF_STOP RF_STORE PKV163 PKV164 KVSIGN E180_FUSE
smoke() { export J115_CHK=1 J157_CRC=1 W179_ROWS=3 W179_LAYERS=0,7; local r=0; run $1 $2 8 && chk $1 $2 || r=1; unset J115_CHK J157_CRC W179_ROWS W179_LAYERS; return $r; }
for j in "$@"; do r=0; case $j in
 unit183) export E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all
  python -u $C/gpu183.py 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|FutureWarning" | tee logs/$j.log | cut -c1-1500; tail -n 1 logs/$j.log | grep -q "^gpu183 PASS" || { echo "gpu183 FAIL"; bad=1; };;
 n183_*) s=${j#n183_}; [ -s $O/o180_$s.jsonl ] || smoke $s o180_$s || r=1; export E180_FUSE=1; smoke $s $j || r=1; unset E180_FUSE; grep '^\[k183\]' logs/$j.log; grep -q "'fused[_row]*': [1-9]" logs/$j.log && python3 $C/cmp180.py $O/o180_$s.jsonl $O/$j.jsonl || r=1; [ $r = 0 ] && echo "$j PASS" || { echo "$j FAIL"; bad=1; };;
 w183*_*_*) k=${j%%_*}; s=${j#*_}; n=${s%%_*}; s=${s#*_}; [[ $k == *o ]] || export E180_FUSE=1; if [[ $k == w183f* ]]; then export RF_STOP=${V179_STEPS:-4000}; else export RF_PROF=${V179_PROF:-1500} RF_STOP=1000000; fi
  run $s $j $n || r=1; if [[ $k == w183f* ]]; then python3 $C/mk179k.py speed logs/$j.log; else grep '^\[prof\] .*ms a step' logs/$j.log && grep ' _k[12] \| _f32 \| _comp \| _sts \| _rsr \| _m0 ' logs/$j.log | tr -s ' ' | cut -c1-200 || r=1; fi; grep '^\[k183\]' logs/$j.log; unset RF_PROF RF_STOP E180_FUSE; [ $r = 0 ] && echo "$j complete" || { echo "$j FAIL"; bad=1; };;
 *) echo "unknown $j"; bad=1;;
esac; done; exit $bad
