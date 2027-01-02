"""prefix429.py (Slurm CPU job; step 429, owed from p212): are the tokens of one write rule the same before the first cut (or to the end of both, if they end before it), widths falling (100 slots) and nothing lowered (60 slots, carriers)? every write: Og, Ov / Yw, Yx; once in 9: Of, Oi / Yn, Yo. Same seed, same store until the first cut. Prints the first unlike token against the item's first cut: if texts part earlier, the two sets are other draws and the interaction compares draws, not the same texts"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C={len(y['prompt_ids']):y['meta']['tab'][0][0]-len(y['prompt_ids']) for y in json.load(open(D+'E-0191/specs/q179u50Og0.json'))['rows']}
def rd(n):
    o={}
    for l in open(f'{D}E-0194/b/q179u50{n}.jsonl'):
        i=l.find('"rid"');g=l[i:i+90].split('"')[3]
        if g.startswith('c9r'): continue
        v=[]
        for k in('"prompt_ids"','"gen"'): a=l.find('[',l.find(k));v.append(np.array(json.loads(l[a:l.find(']',a)+1]),np.int32))
        o[g.split('_')[0]]=(len(v[0]),v[1])
    return o
for t,P in(('every write',(('Og','Yw'),('Ov','Yx'))),('once in 9',(('Of','Yn'),('Oi','Yo')))):
    for a,b in P:
        F,c,e=[],[],[]
        for p in '01':
            x,y=rd(a+p),rd(b+p);assert set(x)==set(y) and len(x)==200
            for g in x: u,v=x[g][1],y[g][1];n=min(len(u),len(v));d=np.nonzero(u[:n]!=v[:n])[0];q=C[x[g][0]];F.append(d[0] if len(d) else n if len(u)!=len(v) and n<q else 1<<20);c.append(q);e.append(len(u)==len(v)<q)
        F,c=np.array(F),np.array(c);print(t,a,b,'| ended alike before the cut %d'%sum(e),'| first unlike token: median %d, 90th %d | texts alike up to the first cut %d of %d'%(np.median(F),np.percentile(F,90),(F>=c).sum(),len(F)),flush=True)
