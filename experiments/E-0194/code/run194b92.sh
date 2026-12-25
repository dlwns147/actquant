#!/bin/bash
# run194b92.sh SPEC...: step 92 (law named by the arm: Ra Rb K56 F16) (rmix83.py, all heads freed, mean law only): b{D0r,D0c,H0r,H0c}_KK, e35_ARM, s91_ARM -> E-0194/b/NAME.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; unset E194_SMAP E194_S E194_ENTRY E194_SHADOW
export E190_LAM=32 E190_EPS=0.2 E194_LCHK=0 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194b91_${CUDA_VISIBLE_DEVICES:-0}
for j in "$@"; do S=specs/$j.json; case $j in *Ra*) L_=Ra;; *Rb*) L_=Rb;; *K56*) L_=K56;; *F16*) L_=F16;; *D0r*) L_=D0r;; *D0c*) L_=D0c;; *H0r*) L_=H0r;; *H0c*) L_=H0c;; *) echo "unknown $j"; exit 3;; esac
case $L_ in D*|Ra|Rb|K56|F16) export E168_PLAN=$A/E-0189/plans/DB7.pt E191_CMP=DB7_u2;; H*) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; esac; export E191_LIN=$L_
L=logs/$j.log; o=$O/${j#b}.jsonl; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/rmix83.py --spec $S --out $o > $L 2>&1 && { grep "^\[rmix83\]\|^\[lin191\]\|^\[mix70\] s" $L | cut -c1-500; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
