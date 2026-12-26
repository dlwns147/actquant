"""score133.py (host): step 133, frozen reading of plan.md, written before any grade: E32 (FA) against the published recipe DB7 (FC), HX1017 (FH) beside, 746 items of the second pool; natural first, groups by the original's WHOLE text (ref130 for 410 items, ref133 for 336; later of two seeds)"""
import json,os,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';od=A+'E-0194/b/results/';TK=('math','zebra');TE=248069;rg=np.random.default_rng(0);J=lambda f:map(json.loads,open(f))
def nat(n):
    o={}
    for e in('','_e35'):
        for t in TK:
            f=od+f'pu_{n}_{t}{e}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in J(f)})
    return o
N=dict(E32='FA',DB7='FC',HX='FH');F13=json.load(open(od+'d113_forced.json'))['forced'];F={k:F13.get(a) for k,a in N.items()};assert all(F.values()),'not graded';P={k:nat('d13'+a) for k,a in N.items()};I=sorted(P['E32']);assert len(I)==746 and all(set(P[k])==set(I) for k in N)
def ref():
    W=[]
    for s in(1,2):
        w={}
        for r in('ref130','ref133'):
            f=A+f'E-0194/b/{r}_{s}.jsonl'
            if os.path.exists(f): w.update({(x['meta']['task'],x['group']):len(x['gen']) if x['stopped'] and TE in x['gen'] else 10**6 for x in J(f)})
        W.append(w)
    return {k:max(w[k] for w in W) for k in W[0] if k in W[1]}
B=ref();print('original on file for',len(set(B)&set(I)),'of 746')
one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);end=lambda n,k:not P[n][k][2] and P[n][k][1]<=8192
def ci(d): m=d[rg.integers(0,len(d),(10000,len(d)))].mean(1);return d.mean(),*np.percentile(m,(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t;R={}
for nm,h in(('all',lambda k:1),('original by 4,096',lambda k:B.get(k,-1)>0 and B[k]<=4096),('4,096-8,192',lambda k:4096<B.get(k,-1)<=8192),('8,192-16,384',lambda k:8192<B.get(k,-1)<=16384),('not in 16,384',lambda k:B.get(k,-1)>16384),('hard maths',lambda k:k[0]=='math'),('puzzles',lambda k:k[0]=='zebra')):
    K=[k for k in I if h(k)]
    if not K: continue
    print('##',nm,len(K),'natural / enforced / ended',' | '.join('%s %.1f / %.1f / %.1f'%(n,*(np.mean([one(n,k,f) for k in K]) for f in(0,1)),100*np.mean([end(n,k) for k in K])) for n in N))
    for x,y in(('E32','DB7'),('E32','HX'),('HX','DB7')):
        d=[np.array([one(x,k,f)-one(y,k,f) for k in K]) for f in(0,1)];bo=sum(d[0][i]/100 for i,k in enumerate(K) if end(x,k) and end(y,k));R[nm,x,y]=[ci(v) for v in d];print('   %s - %s natural %s | enforced %s | net items %+d, of them both ended %+d'%(x,y,*map(q,R[nm,x,y]),d[0].sum()/100,bo))
n_,e_=R['all','E32','DB7'];print('FROZEN:','CONFIRMED' if n_[1]>0 and e_[2]>0 else 'REFUTED' if n_[2]<0 or (n_[0]<2 and n_[1]<=0) else 'OPEN')
