#!/bin/bash
# E-0128 p34 post (CPU, gs15 cwd E-0128 after env128g): unit cells -> window table -> state costs on W16 traces -> merged costs (KV from p24) -> DP K3 82.18 MB -> plan -> accjobs lines.
set -e
X=/SSD/actquant_rloop/E-0128; cd $X; source code/env128g.sh
python3 code/mkwin24.py p34/cells p34/traces_w16.json p9/uplans/units.json p34/units34
python3 code/mkcosts9.py p34/units34_win.npz p9/uplans/units.json p34/costs34_state.npz
python3 - <<'PY'
import numpy as np
A = np.load('p34/costs34_state.npz'); B = np.load('p24/costs24w16.npz'); d = {k: B[k] for k in B.files}
for k in ('st', 'st_se'): d[k] = A[k]
d['n_valid'] = A['n_valid']; np.savez('p34/costs34.npz', **d); print('merged: kv from p24/costs24w16, st from W16 traces')
PY
rm -rf p34/dp; TARGETS=82.18 python3 code/mkjoint24.py p34/costs34.npz p34/dp > p34/dp.log 2>&1; tail -2 p34/dp.log | cut -c1-600
rm -rf p34/cv; mkdir p34/cv; cp p34/dp/bits_K3D82.npy p34/cv/bits_DW16.npy; python3 p12/conv_p12.py p34/cv
python3 code/ana_p34_units.py p24/costs24w16.npz p34/costs34.npz results/p26b/bits_DW82.npy p27/bits_DG82.npy p34/dp/bits_K3D82.npy p34/dp/plans12.json p34/units.md
SB=$(python3 -c "import json;print(json.load(open('p34/dp/plans12.json'))['res']['K3D82']['state_bytes'])")
P=$X/p34/cv/plan_DW16.pt
echo "DW16|J|K3 DW16 $P $SB -|0,1" >> p12/accjobs.txt; echo "DW16r|J|K3 DW16 $P $SB -|2,3" >> p12/accjobs.txt
echo "post ok state_bytes $SB"
