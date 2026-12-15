"""E-0128 p6 step 1 (CPU): best cell vs best single fixed split per (cap, length-bin) slot, from existing rows."""
import json, glob, re, collections, sys, os
import numpy as np
R='/login2-data/leesangjun/SJ/actquant/rloop/experiments/'
SETS={
 'dev':   [('E-0132/results/p3/devS/pu_*.jsonl'),('E-0132/results/p2/pu_*.jsonl'),('E-0128/results/p4/acc/pu_*.jsonl')],
 'fresh': [('E-0132/results/p3/pu/pu_*.jsonl'),('E-0132/results/p4/pu/pu_*.jsonl')],
}
BINS=[('<4K',0,4096),('4-8K',4096,8192),('8-16K',8192,10**9)]
def load(globs):
    d=collections.defaultdict(dict)   # (cell,cap) -> (id,k)->value, plus len
    for g in globs:
        for f in sorted(glob.glob(R+g)):
            for l in open(f):
                r=json.loads(l)
                cell=re.sub(r'_m\d+_k\d+$','',r['arm']); cap=round(r['M']/1e6) if r['M']%1000000==0 else r['M']/1e6
                cap={96:96,128:128,160:160,192:192}.get(int(round(r['M']/1.0e6)), int(round(r['M']/1.0e6)))
                d[(cell,cap)][(r['id'],r['k'])]=(r['value'],r['n_in']+r['n_gen'])
    return d
def se(items):  # items: dict item->list of diffs -> mean, clustered SE
    m=np.array([np.mean(v) for v in items.values()]); n=len(m)
    return m.mean()*100, (m.std(ddof=1)/np.sqrt(n))*100 if n>1 else float('nan')
out={}
for name,gl in SETS.items():
    d=load(gl); caps=sorted({c for _,c in d})
    print(f'\n=== {name} ===')
    cells=sorted({c for c,_ in d})
    # complete cells per cap only
    tab={}
    for cap in caps:
        ref=d.get(('K3-fp32',cap))
        if not ref: continue
        for b,lo,hi in BINS:
            keys=[k for k,(v,L) in ref.items() if lo<=L<hi]
            if not keys: continue
            accs={}
            for c in cells:
                dd=d.get((c,cap))
                if dd and all(k in dd for k in ref):   # complete cell
                    accs[c]=np.mean([dd[k][0] for k in keys])*100
            tab[(cap,b)]=(len(keys),accs)
    allc=sorted({c for _,(n,a) in tab.items() for c in a})
    print('slot n | '+' | '.join(allc)+' | best')
    for s,(n,a) in tab.items():
        best=max(a,key=a.get)
        print(s,n,' '.join(f'{a.get(c,float("nan")):.1f}' for c in allc),'|',best,f'{a[best]:.1f}')
    # best single fixed split: cells measured at ALL slots; regret = pooled over slots mean & max
    full=[c for c in allc if all(c in a for _,(n,a) in tab.items())]
    print('cells complete at every slot:',full)
    res={}
    for c in full:
        reg={s:max(a.values())-a[c] for s,(n,a) in tab.items()}
        w=sum(n for n,_ in tab.values())
        mean=sum(reg[s]*tab[s][0] for s in reg)/w
        worst=max(reg,key=reg.get)
        res[c]=(mean,worst,reg[worst])
        print(f'{c:12s} mean regret {mean:5.2f}  max {reg[worst]:5.1f} at {worst}')
    out[name]={'tab':{f'{s[0]}|{s[1]}':v for s,v in tab.items()},'regret':{c:v for c,v in res.items()}}
json.dump(out,open(R+'E-0128/results/p6/regret_step1.json','w'),indent=1,default=str)
