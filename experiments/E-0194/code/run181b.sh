#!/bin/bash
# run181b.sh s0_0-1_b1 : price164h.py on ONE text and ONE cut (1152), batch 1, as step 181's smoke runs it; then the parity check of the smoke against THIS file. Tells whether the miss against p164h_s0_0-8.npz (6 rows padded together, BF16) is batch rounding + flipped label draws or a fault of replay181.py
set -u; H=$(dirname "$0"); S=1152 B=1 TAG=b1 bash $H/run164h.sh s0_0-1 || exit 1
cd /SSD/actquant_rloop/E-0191; export PYTHONPATH=$H:${PYTHONPATH:-} KVC=OURS KREF=4 S=1152 PB=0,64,256,1024,2048
echo "== replay181 against the same batch"; python -u $H/replay181.py check out/f/p181_smoke.npz out/f/p164h_s0_0-1_b1.npz
echo "== price164h batch 1 against its own file of 6 rows"; python - <<'P'
import numpy as np
z,y=np.load('out/f/p164h_s0_0-1_b1.npz'),np.load('out/f/p164h_s0_0-8.npz');r=y['rids'].tolist().index(z['rids'][0]);b=y['s'].tolist().index(1152)
print('N',z['N'][0,0],y['N'][r,b])
for k,f in(('st_S1',lambda x:x),('st_I',lambda x:x[...,1])):
    u,v=f(z[k][0,0]).reshape(-1,5),f(y[k][r,b]).reshape(-1,5)
    for w in range(5): print(k,w,'r %.5f energy %.4f'%(np.corrcoef(u[:,w],v[:,w])[0,1],(u[:,w]**2).sum()/(v[:,w]**2).sum()))
P
exit 0
