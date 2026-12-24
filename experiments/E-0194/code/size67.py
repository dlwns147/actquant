"""size67.py: descriptive (partner p24). HC against the switch by puzzle size: right at the end, cut, thinking closed by L; development items (two seeds) and never-used items (one)"""
import json,glob,numpy as np
from final194 import B,get,J
C=248069;b=f'{B}/E-0194/b/'
def cl(p):
    o={}
    for f in sorted(glob.glob(b+p)):
        for r in J(f):
            m=r['meta']
            if m['task']=='zebra': g=r['gen'];o[r['group']]=(len(m['gold']['rows']),len(m['gold']['header'])-1,g.index(C) if C in g else 10**9)
    return o
S=dict(dev=((('HC','HC_0[0-7].jsonl'),('HC2','HC2_0[0-7].jsonl')),(('SW','F1u_0[0-7].jsonl'),('SW2','F1u2_0[0-7].jsonl'))),fresh=((('fzHC','bfz_HC_0[0-6].jsonl'),),(('fzSW','bfz_F1u_0[0-6].jsonl'),)))
rg=np.random.default_rng(0);P={}
for s,(h,w) in S.items():
    T={n:cl(p) for n,p in h+w};U={n:get(n) for n,_ in h+w};k0=h[0][0];I=sorted(T[k0]);print('##',s,len(I),[len(set(T[n])&set(I)) for n in T],[sum(u[3]=='zebra' for u in U[n].values()) for n in U])
    sz=np.array([T[k0][k][0] for k in I]);av=lambda A,f:np.mean([[f(n,k) for k in I] for n,_ in A],0)
    F={'right':lambda n,k:U[n][k][0],'cut':lambda n,k:U[n][k][1],**{f'closed {L}':(lambda n,k,L=L:100.*(T[n][k][2]<=L)) for L in(4096,8192,12288,16384)}}
    for nm,m in(('2-3',sz<=3),('4',sz==4),('5-6',sz>=5)):
        i=np.where(m)[0];j=rg.integers(0,len(i),(5000,len(i)));out=[]
        for f,fn in F.items(): x,y=av(h,fn)[i],av(w,fn)[i];d=y-x;out.append('%s %.1f/%.1f %+.1f [%.1f, %.1f]'%(f,x.mean(),y.mean(),d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
        P.setdefault(nm,[]).append((av(w,F['right'])-av(h,F['right']))[i]);print(f'  houses {nm} n {len(i)} HC/SW, SW-HC:',' | '.join(out))
for nm,(a,c) in P.items(): d=np.concatenate([a,c]);j=rg.integers(0,len(d),(5000,len(d)));print('both sets, right SW - HC, houses',nm,len(d),'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
