# late419.py (step 419, files only; round i42: Codex's crossover of the write rule at the first state cut): among texts still open at the FIRST STATE CUT, does once in 9 (Of) end right more often than every write (Og, Ov)?
# Forecast of 'every write, then once in 9 from the first cut on' = every write's right before the cut + (share still open) x Of's right rate after it. Selection: fewer of Of's texts ended early, so its open ones hold more easy texts: favours Of.
import json,os,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';g=np.random.default_rng(0);P={}
for c in('u50','u60','r50'):
    cut={}
    for s in(0,1):
        for x in json.load(open(D+f'E-0191/specs/q179{c}Of{s}.json'))['rows']:
            m=x['meta'];cut[x['group']+'#'+x['rid'][-1]]=min(n for n,e in m['tab'] if 'v' in e)
    A={a:json.load(open(D+f'E-0194/b/results/side_q179{c}{a}.json'))['rows'] for a in('Of','Og','Ov') if os.path.exists(D+f'E-0194/b/results/side_q179{c}{a}.json')}
    I=sorted({k.split('#')[0] for k in A['Of']}&{k.split('#')[0] for k in A['Og']})
    T={i:A['Of'][i+'#1']['task'] for i in I}
    for t in('math','zebra','all'):
        J=[i for i in I if t in(T[i],'all')]
        M={a:np.array([[[r['right']*(r['p']+r['n']<=q),r['right'],float(not(r['stopped'] and r['p']+r['n']<=q))] for s in'12' for r,q in[(R[i+'#'+s],cut[i+'#'+s])]] for i in J]) for a,R in A.items()} # item x seed x (right before, right, open)
        def st(ix):
            o={}
            for a in M: b,r,u=100*M[a][ix].mean((0,1)); o[a]=(b,r,u,100*(r-b)/u)
            h=o['Of'][3]; w=[a for a in M if a!='Of']; b=np.mean([o[a][0] for a in w]);r=np.mean([o[a][1] for a in w]);u=np.mean([o[a][2] for a in w])
            return o,np.array([b+u*h/100-r,h-100*(r-b)/u,o['Of'][0]-b])
        o,d=st(np.arange(len(J))); B=np.array([st(g.integers(len(J),size=len(J)))[1] for _ in range(4000)]); lo,hi=np.percentile(B,(2.5,97.5),axis=0); P[c,t]=d
        print(c,f'{t:5s}',len(J),'items | '+' | '.join(f'{a} right before cut {v[0]:.1f}, all {v[1]:.1f}, open at cut {v[2]:.1f}, of those right later {v[3]:.1f}' for a,v in o.items()))
        print('      FORECAST switch at the cut - every write %+.1f [%.1f, %.1f]; right later, once in 9 - every write %+.1f [%.1f, %.1f]; right before the cut %+.1f [%.1f, %.1f]'%sum(((d[k],lo[k],hi[k]) for k in range(3)),()))
