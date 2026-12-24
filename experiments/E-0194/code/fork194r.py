"""fork194r.py: step 16. Closed within 1,024 free tokens after the same prefix: D0, D22, D22c (kR_DB7), HX (kR_HX); prompt bootstrap; share of the gap"""
import json,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/';A={}
for f in('kR_DB7','kR_HX'):
    for l in open(R+f+'.jsonl'): r=json.loads(l);g=r['gen'][r['t_b']:];A.setdefault(r['meta']['res'],{}).setdefault(r['group'],[]).append(100.*(248069 in g))
for l in open(R+'k_EX.jsonl'): r=json.loads(l);A.setdefault('EX',{}).setdefault(r['group'],[]).append(100.*(248069 in r['gen'][r['t_b']:]))
G=sorted(A['D0']);assert all(sorted(v)==G and all(len(x)==4 for x in v.values()) for v in A.values());M={a:np.array([np.mean(v[g]) for g in G]) for a,v in A.items()};j=np.random.default_rng(0).integers(0,len(G),(4000,len(G)));print('prompts',len(G),{a:round(float(v.mean()),1) for a,v in M.items()})
for a,b in(('D22','D0'),('D22','D22c'),('D22c','D0'),('HX','D0'),('HX','D22')): d=M[a]-M[b];print(f'{a} - {b}: {d.mean():+.1f} [%.1f, %.1f]'%tuple(np.percentile(d[j].mean(1),[2.5,97.5])))
s=(M['D22']-M['D0'])[j].mean(1)/(M['HX']-M['D0'])[j].mean(1);print('share of the gap %.2f [%.2f, %.2f]'%((M['D22']-M['D0']).mean()/(M['HX']-M['D0']).mean(),*np.percentile(s,[2.5,97.5])))
