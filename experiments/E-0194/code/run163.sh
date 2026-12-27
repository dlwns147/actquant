#!/bin/bash
# run163.sh unit | smoke | NAME BASE.py: step 163, packed KV store (pkv163.py), one GPU; settings and output places of run159.sh
#  unit   gpu163.py (below 15 min; the first start on a node builds the kernel, about 2.5 min) -> last line 'gpu163 PASS' / 'gpu163 FAIL'
#  smoke  spec s159 (10 rows) through joint159.py: s163r BF16 store | s163p packed store | s163c packed store with all of the driver's checks (J115_CHK=1; its copies are in its memory figure) -> smoke163.py -> 's163 SMOKE PASS' / 'FAIL'
#  NAME BASE.py   spec specs/NAME.json with driver BASE.py on the packed store (PKV163=0: on the BF16 store), output b/NAME_pk.jsonl
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; A2) echo $A/E-0194/A2.pt;; *) return 3;; esac; }
envs() { p=($(python3 -c "import json;d=json.load(open('specs/$1.json'));print(len(d['rows']),d['plan'],d['cmp'],d['plan2'],d['cmp2'])")) || { echo "$1: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]} TRITON_CACHE_DIR=/tmp/triton_158_joint158_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] && [ -n "$E194_PLANB" ]; }
run() { local n=$1 s=$2 b=$3; envs $s || return 3; python -u $C/joint163.py --base $b --spec specs/$s.json --out $O/$n.jsonl > logs/$n.log 2>&1 && { grep "^\[p163\]\|^\[pkv163\]\|^\[j107\] [^r]\|br185\] done" logs/$n.log | cut -c1-900; echo "$n ok"; } || { tail -n 15 logs/$n.log | cut -c1-500; echo "$n FAIL"; return 1; }; }
case $1 in
 unit) envs s159 || exit 3; python -u $C/gpu163.py 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning" | cut -c1-900 | tee logs/gpu163.log; tail -n 1 logs/gpu163.log | grep -q "^gpu163 PASS" || { echo "gpu163 FAIL"; exit 1; };;
 smoke) b=0; PKV163=0 run s163r s159 joint159.py || b=1; PKV163=1 run s163p s159 joint159.py || b=1; PKV163=1 J115_CHK=1 run s163c s159 joint159.py || b=1
  if [ $b = 0 ]; then python3 $C/smoke163.py $O/s163r.jsonl $O/s163p.jsonl || b=1; echo "-- the packed store against itself, without and with checks"; python3 $C/smoke163.py $O/s163p.jsonl $O/s163c.jsonl || b=1; fi; [ $b = 0 ] && echo "s163 SMOKE PASS" || { echo "s163 SMOKE FAIL"; exit 1; };;
 *) run $1_pk $1 ${2:-joint159.py};;
esac
