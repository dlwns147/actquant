"""score127.py (host): step 127, frozen reading in plan.md, written before any output: slip of O7 W7 C7 V7 (text x kind of error of the price) by score114.py's measures, beside HXp and I7"""
import os,numpy as np
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score114.py')).read();N_="N='HXu HXp I7 G7 G8 A2 A2p DBu DBp U4S'.split()";assert N_ in s
s=s.replace(N_,"N='HXp DBp W32 V32 P32'.split()").replace("f'E-0194/b/t114_{a}_{i}.jsonl'","('E-0194/b/t117_%s_%d.jsonl' if a in('W32','V32','P32') else 'E-0194/b/t114_%s_%d.jsonl')%(a,i)")
exec(s[:s.index("if 'HXu' in D:")]);assert set(N)<=set(D),'arms missing'
sl={a:D[a][zb,5] for a in N};f=lambda v:'%+.1f [%.1f, %.1f]'%tuple(v);d=lambda a,b:ci(sl[a]-sl[b])
print('slip a puzzle',{a:round(float(sl[a].mean()),1) for a in N},'medians',{a:round(float(np.median(sl[a])),1) for a in N},'| over 50:',{a:int((sl[a]>50).sum()) for a in N},'| thinking',{a:round(float(D[a][:,0].mean()),1) for a in N},'| closing',{a:round(float(D[a][:,1].mean()),2) for a in N})
v=d('P32','W32');print('P32 - W32',f(v),'| P32 - DBp',f(d('P32','DBp')),'| V32 - P32',f(d('V32','P32')),'| P32 - HXp',f(d('P32','HXp')));print('FROZEN:','DEPLOYED ERROR' if v[1]>0 else 'PLACES' if v[1]>-5 and v[2]<5 else 'OPEN')
