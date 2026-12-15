"""p6: one-search front lookups (v1 front, largest feasible L in {4K,8K,16K}, as p3h) for caps 64/96/128/192/256 -> plan jsons"""
import numpy as np, sys, os, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import enc128 as E, dp128 as D
H=os.path.dirname(os.path.abspath(__file__)); E.set_ring(H+'/reservation.json'); rank=E.load_rank(H+'/../results/calib128.npz')
z=np.load(H+'/../results/costs_v1.npz'); r=D.run(z['kv'],z['st'],rank,None)
fz=np.load(H+'/../results/dp/v1/front.npz'); assert len(fz['cost'])==len(r['cost']) and np.allclose(fz['cost'],r['cost'])
out=H+'/../results/p6/plans'; os.makedirs(out,exist_ok=True); picks={}
for M in (64,96,128,192,256):
    for L in (16384,8192,4096):
        p=D.lookup(r,M,L)
        if p: break
    i,t=p; d=E.plan_json(D.X_of(r,i),rank); d.update(cost=float(r['cost'][i]),idx=int(i),id=f'fp{i:06d}')
    json.dump(d,open(f'{out}/M{M}L{L//1024}K.json','w')); picks[M]=dict(L=L,idx=int(i),total=t,f2=int(r['f2'][i]),f3=int(r['f3'][i]),cost=float(r['cost'][i]),desc=D.describe(D.X_of(r,i)))
    print(M,picks[M])
json.dump(picks,open(out+'/../picks.json','w'),indent=1)
