"""len130.py (host): user 12-26 18:33: split every comparison by how long the wholly uncompressed original needs. Arms of step 106 (634 items) by where the ORIGINAL closes its thinking (the later of its two runs, vLLM, cap 16,384). Post hoc, no GPU. Arms against each other only: the original defines the bins, so it is not compared"""
import json,os,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';od=A+'E-0194/b/results/';TK=('math','zebra');TE=248069;cl=[]
for n in('REF','REF2'):
    o={}
    for t in TK:
        for r in map(json.loads,open(od+f'rows_{n}_{t}.jsonl')): g=r['gen_ids'];o[t,r['id']]=g.index(TE)+1 if TE in g else 10**6
    cl.append(o)
b=lambda k:max(c[k] for c in cl)
def nat(n):
    o={}
    for s in('','_e35'):
        for t in TK:
            f=od+f'pu_{n}_{t}{s}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in map(json.loads,open(f))})
    return o
F=json.load(open(od+'d106_forced.json'))['forced'];N=('SP','KO','JS');P={a:nat('d6'+a) for a in N};I0=sorted(P['KO']);assert len(I0)==634 and set(I0)==set(cl[0]);rg=np.random.default_rng(0)
one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2])
def ci(d): m=d[rg.integers(0,len(d),(10000,len(d)))].mean(1);return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(m,(2.5,97.5)))
for nm,lo,hi in(('all',0,10**7),('original closes by 4,096',0,4096),('4,096-8,192',4096,8192),('8,192-16,384',8192,16384),('not by 16,384 in both runs',16384,10**7)):
    I=[k for k in I0 if lo<b(k)<=hi];v={(a,f):np.array([one(a,k,f) for k in I]) for a in N for f in(0,1)}
    print('##',nm,len(I),'maths',sum(k[0]=='math' for k in I),'| natural / enforced',' | '.join('%s %.1f / %.1f'%(a,v[a,0].mean(),v[a,1].mean()) for a in N))
    for x,y in(('KO','SP'),('JS','KO')): print('   %s - %s natural %s | enforced %s'%(x,y,*(ci(v[x,f]-v[y,f]) for f in(0,1))))
