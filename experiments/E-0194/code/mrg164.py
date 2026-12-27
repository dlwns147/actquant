"""mrg164.py PART [chk]: joins p164h_PART_{1152,4224,6144}.npz (run164g.sh, one switch time a pass) into p164h_PART.npz along the time axis; every key without that axis must be equal in the three"""
import sys,os,numpy as np
D='/SSD/actquant_rloop/E-0191/out/f/' if os.path.isdir('/SSD/actquant_rloop/E-0191/out/f') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/'
p=sys.argv[1];S=(1152,4224,6144);Z=[dict(np.load(f'{D}p164h_{p}_{s}.npz')) for s in S];n=len(Z[0]['rids']);O={}
for k in Z[0]:
    v=[z[k] for z in Z];a=v[0]
    if k=='s': assert [int(np.ravel(x)[0]) for x in v]==list(S);O[k]=np.array(S);continue
    ax=1 if a.ndim>=2 and a.shape[:2]==(n,1) else 0 if k.startswith('kv_bytes') and a.ndim>=1 and a.shape[0]==1 else None
    if ax is None: assert all(np.array_equal(x,a) for x in v),(k,a.shape);O[k]=a
    else: O[k]=np.concatenate(v,ax)
np.savez(f'{D}p164h_{p}.npz',**O);print('joined',p,{k:O[k].shape for k in('st_I','kv_I')})
