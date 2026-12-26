"""score125.py (host): step 125, frozen reading in plan.md, written before any output: slip of O7 W7 C7 V7 (text x kind of error of the price) by score114.py's measures, beside HXp and I7"""
import os,numpy as np
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score114.py')).read();N_="N='HXu HXp I7 G7 G8 A2 A2p DBu DBp U4S'.split()";assert N_ in s
s=s.replace(N_,"N='HXp DBp W7 V7 W32 V32 W16b'.split()").replace("f'E-0194/b/t114_{a}_{i}.jsonl'","('E-0194/b/t117_%s_%d.jsonl' if a in('W7','V7','W32','V32','W16b') else 'E-0194/b/t114_%s_%d.jsonl')%(a,i)")
exec(s[:s.index("if 'HXu' in D:")]);assert set(N)<=set(D),'arms missing'
sl={a:D[a][zb,5] for a in N};f=lambda v:'%+.1f [%.1f, %.1f]'%tuple(v);d=lambda a,b:ci(sl[a]-sl[b])
print('slip a puzzle',{a:round(float(sl[a].mean()),1) for a in N},'medians',{a:round(float(np.median(sl[a])),1) for a in N},'| over 50:',{a:int((sl[a]>50).sum()) for a in N},'| thinking',{a:round(float(D[a][:,0].mean()),1) for a in N},'| closing',{a:round(float(D[a][:,1].mean()),2) for a in N})
a,b,c=d('W32','W7'),d('W32','HXp'),d('V32','W32');print('W32 - W7',f(a),'| W32 - HXp',f(b),'| V32 - W32',f(c),'| W16b - W7',f(d('W16b','W7')),'| W32 - DBp',f(d('W32','DBp')))
print('FROZEN:','NOISE' if a[2]<0 else 'not NOISE','|','ENOUGH' if b[2]<10 else 'not ENOUGH','|','DEPLOYED ERROR BETTER' if c[1]>0 else 'deployed error not shown better')
