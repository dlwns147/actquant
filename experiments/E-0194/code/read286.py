"""read286.py: step 286. KL over the 2,048 tokens after the one cut, m nats a token; paired ratios over texts"""
import json,numpy as np,os
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';A=['W','K','Kr','Kb','E','Er','Eb','Er1','Er2'];T={}
for b in range(1,5):
    f=P+f'E-0194/b/q179c50V_h285_d{b}.jsonl.sx.npz'
    if not os.path.exists(f): print('missing',b);continue
    z=np.load(f);c={y['rid']:y['meta']['cut'] for y in json.load(open(P+f'E-0191/specs/q179c50V_h285_d{b}.json'))['rows']}
    for r in c: q,a=r[:-2].split('_286');T.setdefault(q,{})[a]=z[r][c[r]:c[r]+2048,2].astype(float)*1e3
G=sorted(T);print(len(G),'texts');g=np.random.default_rng(0);ix=g.integers(0,len(G),(10000,len(G)));M={a:np.array([T[q][a].mean() for q in G]) for a in A}
for a in A: b=M[a][ix].mean(1);print(f'{a:4s} {M[a].mean():7.2f} [{np.quantile(b,.025):.2f}, {np.quantile(b,.975):.2f}] | by 512 '+' '.join('%.1f'%np.mean([T[q][a][u:u+512].mean() for q in G]) for u in range(0,2048,512)))
for a,b in(('K','W'),('Kr','Kb'),('Kr','K'),('Er','Eb'),('Er1','Er2')): l=np.log(M[a]/M[b]);h=l[ix].mean(1);print(f'{a} / {b} = {np.exp(l.mean()):.2f} [{np.exp(np.quantile(h,.025)):.2f}, {np.exp(np.quantile(h,.975)):.2f}]')
