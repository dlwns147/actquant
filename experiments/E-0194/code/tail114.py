"""tail114.py (records only): KL per token of step 110 (32 exact-state texts, plans I7, HX1017 ..) split by how sure the exact state was of the written token (log-probabilities of the text's own generation, EE_0). At a sure token a large KL means the probability of the written token fell: a possible copying slip. Does the order of the plans turn round there?"""
import json,os,sys,numpy as np
A='/SSD/actquant_rloop/' if os.path.isdir('/SSD/actquant_rloop/E-0194/b') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=A+'E-0194/b/n110_%s.jsonl.n103.npz'
N='I7 G7 HX1017 A2 H7 G8 U4S'.split();z={p:np.load(R%p) for p in N};tx=[str(x) for x in z['I7']['texts']];S=[2048,4096,6144]
G={}
for l in open(A+'E-0190/out/d/EE_0.jsonl'):
    r=json.loads(l)
    if r['group'] in tx: G[r['group']]=r
lp=np.full((32,8192),np.nan);x=np.full((32,8192),np.nan);cl=np.full((32,8192),np.nan)
for i,t in enumerate(tx):
    r=G[t];p=len(r['prompt_ids']);k=8192-p;st=np.array([q for q in r['st'][:k]]);assert r['stat_from']==0;lp[i,p:p+len(st)]=st[:,0]      # token gen[j] is predicted at position p-1+j; st has one row less than gen: row j = gen[j+1], read at position p+j
kl={p:z[p]['kl'] for p in N};rid={p:[str(a) for a in z[p]['rids']] for p in N}
K={}
for p in N:
    r=[rid[p].index(f'{t}_none') for t in tx];K[p]=kl[p][r][:,:8192].astype(float)
m=np.zeros((32,8192),bool);m[:,2048:]=True;m&=np.isfinite(lp)&np.isfinite(K['I7']);print('tokens',m.sum())
# alignment check: KL must be larger where the exact state is unsure
c=[np.corrcoef(np.abs(np.roll(lp,s,1))[m][:200000],np.sqrt(np.abs(K['I7'][m][:200000])))[0,1] if np.isfinite(np.roll(lp,s,1)[m]).all() else np.nan for s in(-1,0,1)];print('alignment, correlation of |logp| and sqrt KL at shift -1 0 1',np.round(c,3))
P=np.exp(lp);bins=[('p >= .999',P>=.999),('.99 to .999',(P>=.99)&(P<.999)),('.9 to .99',(P>=.9)&(P<.99)),('.5 to .9',(P>=.5)&(P<.9)),('below .5',P<.5)]
W=np.random.default_rng(114).multinomial(32,np.full(32,1/32),5000)
def ratio(a,b): q=np.percentile((W@a)/(W@b),(2.5,97.5));return f'{a.sum()/b.sum():.2f} [{q[0]:.2f}, {q[1]:.2f}]'
for n,b in bins:
    b=b&m;t={p:np.where(b,K[p],0).sum(1) for p in N};print(f'{n:12s} share of tokens {b.sum()/m.sum():.3f} | KL x 1000 per token',{p:round(1e3*t[p].sum()/b.sum(),2) for p in N},'| I7 / HX1017',ratio(t['I7'],t['HX1017']))
su=(P>=.99)&m
for th in(.01,.05,.2,.7,2.):
    t={p:(su&(K[p]>th)).sum(1).astype(float) for p in N};print(f'sure tokens (p >= .99) with KL above {th}: per 10,000 sure tokens',{p:round(1e4*t[p].sum()/su.sum(),2) for p in N},'| I7 / HX1017',ratio(t['I7'],t['HX1017']) if t['HX1017'].min()>=0 and t['HX1017'].sum()>30 else 'few')
for a,b in((2048,4096),(4096,6144),(6144,8192)): print(a,b,'all tokens, I7 / HX1017',ratio(*(np.where(m[:,a:b],K[p][:,a:b],0).sum(1) for p in('I7','HX1017'))))
