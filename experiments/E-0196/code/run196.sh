# in the container: run195.sh SPEC..   outputs to the storage disk
D=/SSD/actquant_rloop/E-0196; set -o pipefail
cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh; cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; cd /tmp; nvidia-smi -L
export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_195 PYTHONDONTWRITEBYTECODE=1 E170_DM=0 E572_STATE=fp16 E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt E572_PP=1.5
for a in "$@"; do DRV=drv96.py; [[ $a != smoke* ]] || export E573_CHECK=1; [ -s $D/out/$a.jsonl ] && { echo "$a there"; continue; }; S=$D/specs/$a.json; export E93_MF=$(python3 -c "import json;d=json.load(open('$S'));print(d.get('mf') or max(8,len(d['rows'])))")
 python -u ${CODE196:-/SSD/actquant_rloop/work/rloop/experiments/E-0196/code}/${DRV:-drv2.py} --spec $S --out $D/out/$a.tmp > $D/out/$a.log 2>&1 && grep -q "DRV DONE" $D/out/$a.log && mv $D/out/$a.tmp $D/out/$a.jsonl || { tail -25 $D/out/$a.log | cut -c1-600; echo "FAILED $a"; exit 1; }
 grep -aE "need|\[br184\] done|FP16" $D/out/$a.log | cut -c1-400; echo "ok $a"; done
echo "JOB DONE"
