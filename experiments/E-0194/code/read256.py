"""read256.py [smoke] (host): step 256 by the frozen rule of mk256.py. KL column 2 (R || row)"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';sm=sys.argv[1:]==['smoke'];L=[2,128,256,512,1024,1536,2048] if not sm else [2,64,128,200];V={};bad=0;nb=0
for b in ([0] if sm else range(1,9)):
    d=json.load(open(D+f'E-0191/specs/q179c50V_x{b}.json'));z=np.load(D+f'E-0194/b/q179c50V_x{b}.jsonl.sx.npz')
    for r in d['rows']:
        a=r['meta']['arm'][4:]
        if a=='R': continue
        p=len(r['prompt_ids']);e=r['meta']['st'][1]-p-1;x=z[r['rid']];stop=r['meta']['n1']-p;k=x[:,2]
        if a[-1]=='B': nb+=1;q=np.abs(x[e+3:,1:3]).max();bad+=q>0;(q>0) and print('GATE',r['rid'],q)
        V.setdefault((a[:-1],a[-1]),{})[r['group']]=[k[e+u:e+v].mean() if e+v<=stop else np.nan for u,v in zip(L,L[1:])]+[k[e+2:e+L[-1]].sum() if e+L[-1]<=stop else np.nan]
print('GATE both clean = exactly 0:',nb-bad,'of',nb);print('KL a token by lag',L,'| total nats')
for k,v in V.items(): print(*k,len(v),' '.join('%.5f'%t for t in np.nanmean(list(v.values()),0)))
if sm: sys.exit()
rng=np.random.default_rng(256);G=sorted({g for v in V.values() for g in v})
def pack(st,f): return np.nanmean([[V[s,f].get(g,[np.nan]*7) for g in G] for s in st],0)
import warnings;warnings.simplefilter('ignore')
for n,st in (('A (573 heads, three places)',('A20','A40','A60')),('A20',('A20',)),('A40',('A40',)),('A60',('A60',)),('slow 162',('S60',)),('fast 411',('F60',))):
    P,K,S=(pack(st,f) for f in 'PKS');ok=~np.isnan(P[:,5]);P,K,S=P[ok],K[ok],S[ok];i=rng.integers(0,len(P),(10000,len(P)))
    def q(a,b,c,inv=0): t=a[:,c].mean()/b[:,c].mean();u=a[i,c].mean(1)/b[i,c].mean(1);t,u=(1-t,1-u) if inv else (t,u);return '%.2f [%.2f, %.2f]'%(t,*np.percentile(u,[2.5,97.5]))
    print(f'{n}: texts {len(P)} | late: goes with clean KV {q(K,P,5,1)}, goes with clean state {q(S,P,5,1)} | total: KV only / plain {q(S,P,6)}, state only / plain {q(K,P,6)}')
