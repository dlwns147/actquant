#!/bin/bash
# run194c70t.sh [JOB...]: GPU checks of mix70t.py on ONE GPU, 8 rows, 400 tokens (specs t68_KA_c, t68_KN_c); then chk70t.py. Default: all, in this order.
# bA, bN = mix68.py on KA_c (law), KN_c (codec) | p = e 1, all layers freed, p1 = only layers 8-15 (both must equal bN) | zs = e 0 with the mix68 state beside it (must equal bA; log: state difference) | z = e 0 alone (may part by rounding)
# m0, m1, m2 = constant maps (must equal zs, p, r) | mx = mixed 0 / 1 / 2 map in layers 8-15 with the shadows (log: 0 non-zero values of D in the e = 1 heads) | r, r1 = rand seed 1 twice (must repeat) | r8 = rand, blocks of 8
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0; [ $# -gt 0 ] || set -- bA bN p p1 zs z r r1 r8 m0 m1 m2 mx
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70t_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU E93_MF=8
python3 -c "
import json;s=json.load(open('specs/t68_KA_c.json'))
for r in s['rows']: r['sched']=[[1,['rsr']],[2,['stopq@8,9,10,11,12,13,14,15']]]
json.dump(s,open('specs/t70t_c1.json','w'))
import numpy as np
for i in range(3): np.savez(f'specs/t70t_map{i}.npz',s=np.full((24,32),i))
np.savez('specs/t70t_mapx.npz',s=(np.arange(24)[:,None]+np.arange(32)[None])%3)"
for j in "$@"; do P=mix70t.py; S=t68_KA_c; X=E194_S=0; case $j in bA) P=mix68.py;; bN) P=mix68.py; S=t68_KN_c;; z) ;; zs) X="E194_S=0 E194_SHADOW=1";; p) X=E194_S=1;; p1) X=E194_S=1; S=t70t_c1;; r|r1) X="E194_S=rand E194_SEED=1";; r8) X="E194_S=rand E194_SEED=1 E194_BLOCK=8";; m0) X="E194_SMAP=specs/t70t_map0.npz E194_SHADOW=1";; m1) X=E194_SMAP=specs/t70t_map1.npz;; m2) X="E194_SMAP=specs/t70t_map2.npz E194_SEED=1";; mx) X="E194_SMAP=specs/t70t_mapx.npz E194_SEED=1 E194_SHADOW=1"; S=t70t_c1;; *) exit 3;; esac
L=logs/f_t70t_c$j.log; t0=$SECONDS; env $X python -u $C/E-0194/code/$P --spec specs/$S.json --out out/f/t70t_c$j.jsonl > $L 2>&1; r=$?; grep "^\[mix70t\]" $L | cut -c1-600
[ $r = 0 ] && echo "$j ok, $((SECONDS-t0)) s" || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; python3 $C/E-0194/code/chk70t.py; exit $rc
