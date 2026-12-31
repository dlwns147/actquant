"""readw332.py (host): step 332, rule in mkw332.py, written before any output"""
import json,numpy as np,pairsx as P
I=json.load(open('../info332w.json'));z=np.load(f'{P.D}q179c50V_w332_1.jsonl.sxe.npz');assert z['COL'][2]=='kl_pq';v=lambda g,a:z[f'{g}_300g{a}#1'][:,2].astype(float);R=np.random.default_rng(0).integers(0,len(I),(20000,len(I)))
print('exact row, largest KL',max(v(g,'E').max() for g in I));G,W=(np.array([v(g,a)[I[g]['first']:I[g]['end']] .reshape(-1)[:9216].reshape(4,-1).sum(1) for g in I]) for a in 'GW')
def r(x,y): b=y[R].sum(1)/x[R].sum(1);return '%.3f [%.3f, %.3f]'%(y.sum()/x.sum(),*np.percentile(b,[2.5,97.5]))
g,w=G.sum(1),W.sum(1);print('W / G on counters',r(g,w),'above 1 in',(w>g).sum(),'of 8 | by text',(w/g).round(3).tolist(),'| quarters',[r(G[:,k],W[:,k]) for k in range(4)],'| m nats a token G %.2f W %.2f'%(1e3*g.sum()/9216/8,1e3*w.sum()/9216/8))
