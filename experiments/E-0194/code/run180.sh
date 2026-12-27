#!/bin/bash
# run180.sh unit180 | o180_SPEC n180_SPEC .. | x180_N_ARM w180_N_ARM (through gs14b.sh GPU run180.sh ..), inside the container. unit180: gpu180.py, bits then speed, kernels are built first (about 2 min) -> 'gpu180 PASS'
#  o180_SPEC / n180_SPEC  the run of SPEC on the packed KV store as run179k.sh makes it, old / new state write, all checks and state crc on; n180 then compares with o180, value by value (cmp180.py) -> 'n180_SPEC PASS'. SPEC = s179kj s179kp s179w
#  w180_N_ARM[_old]       profile as w179k_N (ms a step, kernels), new state write (or old); x180_N_ARM[_old] speed as v179k_N
#  (accuracy runs: E180_FUSE=1 python go180.py refill179k.py .. in place of python refill179k.py ..)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1: start it through gs14b.sh"; exit 2; }; mkdir -p logs; nvidia-smi -L; bad=0
export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
export J180=$(mktemp); sed -n '/^pt() /,/^chk() /p' $C/run179k.sh | sed 's#python -u $C/refill179k.py#python -u $C/go180.py refill179k.py#; s#/tmp/triton_179k_#/tmp/triton_180_#' > $J180; O=$A/E-0194/b; . $J180; rm -f $J180; declare -f run | grep -q go180.py || { echo "run179k.sh has changed"; exit 2; }
unset J157_CRC RF_MF RF_SAVE RF_STOP RF_STORE PKV163 PKV164 KVSIGN E180_FUSE
for j in "$@"; do case $j in
 [on]180_*) s=${j#?180_}; export J115_CHK=1 J157_CRC=1 W179_ROWS=3 W179_LAYERS=0,7; [ ${j:0:1} = o ] || export E180_FUSE=1; r=0; run $s $j 8 && chk $s $j || r=1; grep '^\[k180\]' logs/$j.log
  if [ ${j:0:1} = n ]; then grep -q "'fused': [1-9]" logs/$j.log && python3 $C/cmp180.py $O/o180_$s.jsonl $O/$j.jsonl || r=1; fi; unset J115_CHK J157_CRC W179_ROWS W179_LAYERS E180_FUSE; [ $r = 0 ] && echo "$j PASS" || { echo "$j FAIL"; bad=1; };;
 [xw]180_*) IFS=_ read -r k n m o <<< "$j"; [ "$o" = old ] || export E180_FUSE=1; if [ $k = w180 ]; then export RF_PROF=${V179_PROF:-1500} RF_STOP=1000000; else [ $n = 200 ] || export RF_STOP=${V179_STEPS:-4000}; fi
  run q179b60${m}0 $j $n && if [ $k = w180 ]; then grep '^\[prof\] .*ms a step\| _k[12] \| _comp \| _sts \| _rsr \| _m0 ' logs/$j.log | tr -s ' ' | cut -c1-220; else python3 $C/mk179k.py speed logs/$j.log; fi && echo "$j complete" || { echo "$j FAIL"; bad=1; }; unset RF_PROF RF_STOP E180_FUSE;;
 unit180*) export E191_CMP=U8h E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_180
  python -u $C/gpu180.py 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning" | cut -c1-1500 | tee logs/$j.log; tail -n 1 logs/$j.log | grep -q "^gpu180 PASS" || { echo "gpu180 FAIL"; bad=1; };;
 *) echo "unknown $j"; bad=1;;
esac; done; exit $bad
