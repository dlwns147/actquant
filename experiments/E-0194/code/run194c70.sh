#!/bin/bash
# run194c70.sh [JOB...]: step 70 GPU checks on ONE GPU, 8 rows, 400 tokens; then chk70.py. Default: all, in this order.
# k = kernels alone, no model (mix70.py ktest) | bA, bN = mix68.py again on KA_c (law), KN_c (codec), so both sides come from the same GPU | z = s 0 | zs = s 0 with the mix68 state beside it (tokens must be bit-equal)
# m0, m1, m2 = constant maps through E194_SMAP (must equal zs, p, r) | mx = mixed 0/1 map in layers 8-15 with both shadows (its log must count 0 differing values in the s = 1 heads)
# p = s 1, all layers freed (must equal bN) | p1 = s 1, only layers 8-15 freed (must equal bN) | r = rand, seed 1 | r1 = the same again (must repeat r)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0; [ $# -gt 0 ] || set -- k bA bN z zs p p1 r r1 m0 m1 m2 mx
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU E93_MF=8
python3 -c "
import json;s=json.load(open('specs/t68_KA_c.json'))
for r in s['rows']: r['sched']=[[1,['rsr']],[2,['stopq@8,9,10,11,12,13,14,15']]]
json.dump(s,open('specs/t70_c1.json','w'))
import numpy as np
for i in range(3): np.savez(f'specs/t70_map{i}.npz',s=np.full((24,32),i))
np.savez('specs/t70_mapx.npz',s=(np.arange(24)[:,None]+np.arange(32)[None])%2)"
for j in "$@"; do P=mix70.py; S=t68_KA_c; X=; case $j in k) ;; bA) P=mix68.py;; bN) P=mix68.py; S=t68_KN_c;; z) X=E194_S=0;; zs) X="E194_S=0 E194_SHADOW=1";; p) X=E194_S=1;; p1) X=E194_S=1; S=t70_c1;; r|r1) X="E194_S=rand E194_SEED=1";; m0) X="E194_SMAP=specs/t70_map0.npz E194_SHADOW=1";; m1) X=E194_SMAP=specs/t70_map1.npz;; m2) X="E194_SMAP=specs/t70_map2.npz E194_SEED=1";; mx) X="E194_SMAP=specs/t70_mapx.npz E194_SHADOW=1"; S=t70_c1;; *) exit 3;; esac
L=logs/f_t70_c$j.log; if [ $j = k ]; then python -u $C/E-0194/code/mix70.py ktest > $L 2>&1; r=$?; grep -v Warning $L | cut -c1-400; else env $X python -u $C/E-0194/code/$P --spec specs/$S.json --out out/f/t70_c$j.jsonl > $L 2>&1; r=$?; grep "^\[mix70\]" $L | cut -c1-400; fi
[ $r = 0 ] && echo "$j ok" || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; python3 $C/E-0194/code/chk70.py; exit $rc
