#!/bin/bash
# run194t76.sh ARM_PART...: step 76, mix76.py on the specs of steps 68 / 69: F0 = F1u, no change (smoke); FD = F1u, 'Wait' -0.24; KU = F1u with 8-15 freed, +0.24; HD = HC, -0.24 -> E-0191/out/f/t76_ARM_PART.jsonl. SM=1: 8 rows, 300 tokens, name t76_ARM_PARTs
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70_${CUDA_VISIBLE_DEVICES:-0} E194_SEED=0
for y in "$@"; do j=${y%_*}; p=${y#*_}; case $j in F0) M=t73_A1; export W76=0;; FD|HD) M=t73_A1; export W76=-0.24;; KU) M=t73_K0; export W76=0.24;; *) exit 3;; esac
case $j in H*) S=specs/t69_J1_${p%s}.json; export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 E191_LIN=HU;; *) S=specs/t68_K1_${p%s}.json; export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU;; esac
[ "${p%s}" = "$p" ] || { python3 -c "import json;d=json.load(open('$S'));d['rows']=[dict(r,n_end=300) for r in d['rows'][:8]];json.dump(d,open('/tmp/s76_$y.json','w'))"; S=/tmp/s76_$y.json; }
export E194_SMAP=specs/$M.npz; [ -f $E194_SMAP ] || exit 4; L=logs/f_t76_$y.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix76.py --spec $S --out out/f/t76_$y.jsonl > $L 2>&1 && { grep "^\[mix7[06]\]" $L | cut -c1-300; echo "$y ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$y FAIL"; }; done; exit $rc
