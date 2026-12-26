# in the container: run195.sh SPEC..   outputs to the storage disk
D=/SSD/actquant_rloop/E-0195; set -o pipefail
cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh; cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; cd /tmp; nvidia-smi -L
export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_195 PYTHONDONTWRITEBYTECODE=1 E170_DM=0 E572_STATE=fp16 E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt E572_PP=1.5
for a in "$@"; do case $a in s32*) DRV=drv5.py;; z*) DRV=drv4.py;; p*|u*) DRV=drv3.py;; *) DRV=drv2.py;; esac; [ $a != psmoke ] || export E573_CHECK=1; [ -s $D/out/$a.jsonl ] && { echo "$a there"; continue; }; S=$D/specs/$a.json; export E93_MF=$(python3 -c "import json;print(max(8,len(json.load(open('$S'))['rows'])))")
 python -u ${CODE195:-/SSD/actquant_rloop/work/rloop/experiments/E-0195/code}/${DRV:-drv2.py} --spec $S --out $D/out/$a.tmp > $D/out/$a.log 2>&1 && grep -q "DRV DONE" $D/out/$a.log && mv $D/out/$a.tmp $D/out/$a.jsonl || { tail -25 $D/out/$a.log | cut -c1-600; echo "FAILED $a"; exit 1; }
 grep -aE "need|\[br184\] done|FP16" $D/out/$a.log | cut -c1-400; echo "ok $a"; done
[ "$1" != smoke ] || python3 - <<'P'
import json; D='/SSD/actquant_rloop/E-0195/'; G=json.load(open(D+'specs/gate.json')); n=0
for r in map(json.loads, open(D+'out/smoke.jsonl')):
    if r['rid'] in G: a=r['gen'][r['t_b']:]; b=G[r['rid']]; k=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b))); n+=k>=300; print('GATE', r['rid'], 'same tokens after the cut', k, 'of', len(b))
    else: print('row', r['rid'], len(r['gen']), 'tokens')
print('GATE', 'PASS' if n>=3 else 'FAIL', n, 'of 4')
P
echo "JOB DONE"
