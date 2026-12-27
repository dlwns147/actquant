#!/bin/bash
# run146p.sh p146ARM.. | p46aARM | p46bARM (ARM = JS JB JK K S P): step 146 repair, peak146p.py = no decoded KV at any step, memory between steps at every token; specs s146ARM / bd46cARM. Output E-0194/b/NAME.jsonl*, log E-0191/logs/NAME.log, then read146p.py check and table. All 8 layers coded together (= the accuracy run)
#  P146N_BLK = blocks decoded at once in a read (working memory): 1; N8 8 unless set
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 E93_MF=1 P146_UNIT=8; unset P146_CMP P146N_KEEP P146N_PLANT; B0=${P146N_BLK:-}
run() { local j=$1 o=$O/$1.jsonl k=bd${1#p}; case $j in p1*) k=s${1#p};; esac
 case $j in p46b*) export P146N_BLK=${B0:-8};; *) export P146N_BLK=${B0:-1};; esac
 case $j in *J[SBK]) export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2;; *) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2; unset E194_PLANB E194_CMPB;; esac
 export TRITON_CACHE_DIR=/tmp/triton_146_${E191_CMP}_${CUDA_VISIBLE_DEVICES:-0}
 if [ $o.p146n.npz -nt specs/$k.json ] && grep -q "^\[p146n\] ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; return 0; fi
 python -u $C/peak146p.py --spec specs/$k.json --out $o --no-graph --stat-from 100000 > logs/$j.log 2>&1 && { grep "^\[p146n\]\|br185\] done" logs/$j.log | cut -c1-700; python3 $C/read146p.py check $j && python3 $C/read146p.py $j; } || { grep "^\[p146n*\]" logs/$j.log | tail -n 30 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 p146J[SBK]|p146[KSP]|p46[ab]J[SBK]|p46[ab][KSP]) run $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
