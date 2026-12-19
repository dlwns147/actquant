#!/bin/bash
# E-0174 p2 qualification, ONE GPU, serial: (1) 16 DeepScaleR rollouts under DB7 on the chunk path, cap 8192, (2) fork174.py. Runs in the tf5 container (/SSD/actquant_rloop/E-0174 = cluster asset tree).
X=/SSD/actquant_rloop/E-0174; cd $X; mkdir -p out; source /SSD/actquant_rloop/E-0168/code/env168e.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0169/p1:$PYTHONPATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E98T_MARGIN=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0168/eng/auto159.json:auto_max E126_BP=0 E169_CHUNK=128
export E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
python3 - <<'P'
import json
d=json.load(open('/SSD/actquant_rloop/E-0174/data/prompts512_172.json')); d=sorted(d,key=lambda x:x['id'])
fit=d[::2][:16]                                  # 16 prompts of the sorted-ID fit half (non-verdict calibration prompts; ids sorted lexicographically)
for i,x in enumerate(fit): x['cap']=8192; x['idx']=str(i)
json.dump(fit,open('/SSD/actquant_rloop/E-0174/data/p2_items16.json','w'))
print(len(fit))
P
E93_MF=16 python3 -u $X/code/gen174.py --row K3P --task sel --seed 174001 --name roll16 --out $X/out --items $X/data/p2_items16.json --cap 8192 > out/gen.log 2>&1; echo "gen rc $?"
tail -n 3 out/gen.log | cut -c1-300
E93_MF=16 python3 -u $X/code/fork174.py $X/out/roll16.jsonl $X/out/fork174_p2.json 16 > out/fork.log 2>&1; echo "fork rc $?"
tail -n 5 out/fork.log | cut -c1-300
echo P2-DONE
