#!/bin/bash
# run108.sh kern | smoke | LO-HI[_WIDTHS] ... | n108_U4A | n108_U4B: step 108 on ONE GPU, parts one after another
#   kern   price102.write against the deployed kernels (codes, scales), uniform widths, on this GPU          smoke  2 texts, 256 writes, every open-loop variant -> out/f/s108_smoke.npz: memory and s per write
#   LO-HI  texts LO:HI of the 32 -> out/f/p108_LO-HI.npz; LO-HI_2.3 = widths 2 and 3 only (when all five do not fit). Env: B texts at once (1; 2 on 48 GB, 4 on 96 GB by estimate), LG layers at once (24; fewer = less memory), OPEN (raw,grid)
#   n108_* the causal arm, panel103.py on the specs of mk108.py -> E-0194/b/n108_*.jsonl.n103.npz
# logs E-0191/logs/f_p108_PART.log, n108_*: E-0191/logs/n108_*.log
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs $A/E-0194/b; rc=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True E190_LAM=32 E190_EPS=0.2; P0=${PYTHONPATH:-}
show() { grep "^texts\|^[0-9]\|^\[kern\]\|^ALL\|^FAIL" $1 | cut -c1-900; }
for j in "$@"; do L=logs/f_p108_$j.log; case $j in
 kern) E93_MF=1 E191_CMP=HX1017_u2 E168_PLAN=$A/E-0183/plans/HX1017.pt PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:$P0 TRITON_CACHE_DIR=/tmp/triton_108_${CUDA_VISIBLE_DEVICES:-0} python -u $C/runaway108.py kern > $L 2>&1;;
 smoke) PYTHONPATH=$C:$P0 T=256 OPEN=raw,pure,grid python -u $C/runaway108.py out/f/s108_smoke.npz 0 2 ${B:-1} > $L 2>&1;;
 n108_*) L=logs/$j.log; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) && [ -f $A/E-0194/${p[1]}.pt ] && [ -f out/coef/${p[2]}_cmp.npz ] || { echo "$j: spec, plan or constants missing here"; rc=1; continue; }
   E168_PLAN=$A/E-0194/${p[1]}.pt E93_MF=${p[0]} E191_CMP=${p[2]} PYTHONPATH=$X/E-0191/code:$X/E-0190/code:$P0 TRITON_CACHE_DIR=/tmp/triton_103_${p[1]}_${CUDA_VISIBLE_DEVICES:-0} python -u $C/panel103.py --spec specs/$j.json --out $A/E-0194/b/$j.jsonl > $L 2>&1;;
 *) [[ $j =~ ^([0-9]+)-([0-9]+)(_([0-9.]+))?$ ]] || { echo "bad part $j"; exit 2; }; w=${BASH_REMATCH[4]:-2.3.4.6.8}; PYTHONPATH=$C:$P0 WS=${w//./,} python -u $C/runaway108.py out/f/p108_$j.npz ${BASH_REMATCH[1]} ${BASH_REMATCH[2]} ${B:-1} > $L 2>&1;;
 esac; r=$?; [ $r = 0 ] && { show $L; grep "^\[n103\] [^r]" $L | cut -c1-600; echo "$j ok"; } || { rc=1; show $L | tail -n 4; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
