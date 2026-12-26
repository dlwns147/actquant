"""score124.py (host): step 124, frozen reading in plan.md, written before any output: slip of O7 W7 C7 V7 (text x kind of error of the price) by score114.py's measures, beside HXp and I7"""
import os,numpy as np
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score114.py')).read();N_="N='HXu HXp I7 G7 G8 A2 A2p DBu DBp U4S'.split()";assert N_ in s
s=s.replace(N_,"N='HXp I7 O7 W7 C7 V7'.split()").replace("f'E-0194/b/t114_{a}_{i}.jsonl'","('E-0194/b/t117_%s_%d.jsonl' if a in('O7','W7','C7','V7') else 'E-0194/b/t114_%s_%d.jsonl')%(a,i)")
exec(s[:s.index("if 'HXu' in D:")]);assert set(N)<=set(D),'arms missing'
sl={a:D[a][zb,5] for a in N};f=lambda v:'%+.1f [%.1f, %.1f]'%tuple(v);gap=ci(sl['O7']-sl['HXp']);te=ci((sl['O7']+sl['C7']-sl['W7']-sl['V7'])/2);er=ci((sl['O7']+sl['W7']-sl['C7']-sl['V7'])/2);ia=ci(sl['O7']-sl['W7']-sl['C7']+sl['V7'])
print('slip a puzzle',{a:round(sl[a].mean(),1) for a in N},'| texts over 50:',{a:int((sl[a]>50).sum()) for a in N},'| thinking loss, nat',{a:round(D[a][:,0].mean(),1) for a in N})
print('O7 - HXp',f(gap),'| main effect of the text',f(te),'| of the kind of error',f(er),'| interaction',f(ia))
print('FROZEN:',' + '.join(k for k,v in(('TEXT',te),('ERROR',er)) if v[1]>0) or 'NEITHER SHOWN','| reaches HX1017:',{a:(f(v),bool(v[2]<10)) for a in('O7','W7','C7','V7') for v in[ci(sl[a]-sl['HXp'])]})
