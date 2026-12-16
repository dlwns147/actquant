#!/bin/bash
# E-0128 p43 chain (gs15 aqrl_main), started detached. Waits p43/prep.done (p43run.sh on GPU 4), then: plans (mkp43 in p43/mk) -> plan_*.pt -> accjobs lines -> screens S43MH,S43WG (GPU 4, 8 items x seed 0) -> p43/screens.done.
# Accuracy jobs P43MH6 (GPU 5) / P43WG6 (GPU 7) are started by p43acc.sh (waits screens.done + GPU < 100 MiB). Never touches GPUs 0-3, 6.
R=/SSD/actquant_rloop/E-0128; cd $R || exit 1; JL=$R/jobs_gs15.jsonl
while [ ! -e p43/prep.done ]; do
  grep -q '"E-0128-p43prep".*"end"' $JL && [ ! -e p43/prep.done ] && { echo "prep failed"; exit 1; }; sleep 30; done
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh
rm -f p43/mk/results/p43; ln -s $R/p43 p43/mk/results/p43; cp code/mkp43.py p43/mk/code/mkp43.py
( cd p43/mk && python3 code/mkp43.py x $R/p43/plans > $R/logs/E-0128-p43-mkp43.log 2>&1 ) || { echo mkp43 failed; exit 1; }
cd $R/p43/plans; cp bits_G_mathhuman.npy bits_P43MH.npy; cp bits_G_wikigen.npy bits_P43WG.npy; mkdir -p ../conv; cp bits_P43MH.npy bits_P43WG.npy ../conv/; cd $R
python3 p12/conv_p12.py p43/conv > logs/E-0128-p43-conv.log 2>&1 || exit 1; mkdir -p p43/plans2; cp p43/conv/plan_P43*.pt p43/plans/
python3 - <<'P'
import json
c = json.load(open('/SSD/actquant_rloop/E-0128/p43/plans/check43.json')); sb = {k: c[k]['state_bytes'] for k in ('G_mathhuman', 'G_wikigen')}
L = ''
for t, k in (('MH', 'G_mathhuman'), ('WG', 'G_wikigen')):
    a = f"K3 P43{t} /SSD/actquant_rloop/E-0128/p43/plans/plan_P43{t}.pt {sb[k]} -"
    L += f"S43{t}|J|{a}|0\nP43{t}6|J|{a}|6,7,8,9\n"
open('/SSD/actquant_rloop/E-0128/p12/accjobs.txt', 'a').write(L); print(L)
P
for t in MH WG; do
  U=$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU 4 busy"; exit 3; }
  ITEMS=screen8_p35.json bash p12/p12acc.sh 4 S43$t > logs/p43screen_S43$t.log 2>&1
done
touch p43/screens.done
