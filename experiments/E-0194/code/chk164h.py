"""chk164h.py P164H.npz: the smoke's check (numpy). Shapes, no NaN, unchanged width costs 0, S1 by write = by read for every KV head, states finite, and, told only: this file's 4 > 3 and 3 > 2 layer sums beside step 103's (KIVI codec, s = 4,096)"""
import sys,numpy as np
f=sys.argv[1];z=np.load(f);k=z['kv_S1'];assert k.shape[2:]==(8,2,4,5) and str(z['kvc'])=='OURS' and int(z['kref'])==4 and z['s'].tolist()==[1152,4224,6144] and np.isfinite(k).all(),k.shape
assert (k[...,3:]==0).all() and (z['kv_I'][...,:3,:].sum(-1)>0).all();a,b=k,z['kv_S1r'].sum(-1);e=abs(a-b).max()/abs(a).max();assert e<1e-4,e;assert np.isfinite(z['st_I']).all() and z['st_I'].shape[2:]==(24,32,5,2)
print('shapes, zero change, by write = by read',f'{e:.1e}')
import os
o=np.load(os.path.join(os.path.dirname(f),'p103_KIVI_s0_0-8.npz'));i=[o['rids'].tolist().index(r) for r in z['rids'].tolist()];q=lambda d,n,s:(d[n][:,s].sum(3) if d[n].ndim==7 else d[n][i,s])
for c,n in((1,'4>3'),(0,'3>2')): print(n,'kv_I, conversion + later writes, mean of the texts, K then V, layers 0 to 7: here',np.round(q(z,'kv_I',1)[...,c,:].sum(-1).mean(0).T,4).tolist(),'| step 103',np.round(q(o,'kv_I',1)[...,c,:].sum(-1).mean(0).T,4).tolist())
r=np.sqrt(z['kv_I'][...,:2,:].sum(-1).mean(0)).mean(0);print('spread of the four heads inside a layer, dearest / cheapest of sqrt(I), 3>2 | 4>3, K then V',np.round((r.max(2)/r.min(2)),2).transpose(2,1,0).tolist());print('S164H SMOKE PASS')
