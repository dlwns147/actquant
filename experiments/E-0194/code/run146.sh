#!/bin/bash
# run146.sh s146 | bd46{a,b}{JS,JB,JK,K,S,P} ..: step 146, measured peak (peak146.py), one text a run on one GPU, eager; places as run144.sh: E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log; then mk146.py check. A complete spec is not run again
#  s146 = smoke: s146JS JB JK K S P, every stage forced on one short text -> s146 SMOKE PASS / FAIL      afterwards, host: python3 read146.py
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 E93_MF=1 P146_UNIT=${P146_UNIT:-1}
run() { local j=$1 o=$O/${1#b}.jsonl
 case $j in *J[SBK]) export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2;; *) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2; unset E194_PLANB E194_CMPB;; esac
 export TRITON_CACHE_DIR=/tmp/triton_146_${E191_CMP}_${CUDA_VISIBLE_DEVICES:-0}
 if [ $o.p146.json -nt specs/$j.json ] && grep -q "^\[p146\] ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; return 0; fi
 python -u $C/peak146.py --spec specs/$j.json --out $o --no-graph --stat-from 100000 > logs/$j.log 2>&1 && { grep "^\[p146\]\|br185\] done" logs/$j.log | cut -c1-900; python3 $C/mk146.py check $j; } || { grep "^\[p146\]" logs/$j.log | tail -n 8 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s146) b=0; export P146_CMP=1; for a in JS JB JK K S P; do run s146$a || b=1; done; unset P146_CMP; [ $b = 0 ] && echo "s146 SMOKE PASS" || { echo "s146 SMOKE FAIL"; rc=1; };;
 bd46[ab]J[SBK]|bd46[ab][KSP]) run $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
