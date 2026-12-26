"""read116.py (host): step 116, written before any output. Predicted slip of the seven state plans from the prices of price116 (log-odds of sure answer tokens; m = ones, r1 r2 = random signs), against the slip measured in step 114 (b), 128 whole texts, all plans on file.
Plan P, text t with n sure tokens: change of the summed log-odds D_w = sum over heads of st_S1[t, h, width of h]; mean per token mu = sum_t D_m / sum_t n; second moment v = mean over r1, r2 of sum_t D_r^2 / sum_t n. Change of one token ~ N(mu, v - mu^2).
MODEL = 100 x mean over texts of sum over its sure tokens (sigmoid(m) - E sigmoid(m + change)), m = the exact state's own log-odds. Rivals from the same run: SQ = sum over heads of I (ones; one squared product a write, published kind), ADD = v with heads added as squares; from step 103 (32 thinking texts, all tokens): G, I."""
import json,os,sys,numpy as np
from scipy.stats import spearmanr
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';O=A+'E-0191/out/f/';W=np.array([2,3,4,6,8]);PL='HX1017 A2 DB7 I7 G7 G8 U4S'.split()
bits=lambda p:np.load(next(f for f in(A+f'E-0194/b/n1{k}_{p}.jsonl.n103.npz' for k in('03','10')) if os.path.exists(f)))['bits'].ravel()
IX={p:np.searchsorted(W,bits(p)) for p in PL};ME=dict(HX1017=(7.8+7.0)/2,A2=(12.8+12.0)/2,DB7=(19.5+21.8)/2,I7=39.4,G7=59.3,G8=4.5,U4S=10.0);me=np.array([ME[p] for p in PL])
Z={};
for i in(0,1):
    for r in map(json.loads,open(O+f't96_{i}_ZERO.jsonl')): Z[r['rid']]=np.array(r['st'],float)[:,0]
wt=np.load(A+'E-0194/w116_m.npz');SS=[s for s in(1024,2048,3072,4096,5120,6144) if os.path.exists(O+f'p116_m_{s}.npz')]
def load(w,k):
    o={}
    for s in SS:
        z=np.load(O+f'p116_{w}_{s}.npz')
        for i,r in enumerate(z['rids']): o[str(r)]=z[k][i,0].reshape(768,5,-1)
    return o
S={w:load(w,'st_S1') for w in('m','r1','r2')};I=load('m','st_I');R=sorted(S['m']);assert all(sorted(S[w])==R for w in S)
n=np.array([wt[r].sum() for r in R]);N=n.sum();a=np.arange(768);sg=lambda x:1/(1+np.exp(-x));gh,gw=np.polynomial.hermite_e.hermegauss(61);gw=gw/gw.sum()
mar={r:(lambda l:l-np.log(-np.expm1(np.minimum(l,-1e-7))))(Z[r][np.flatnonzero(wt[r])-1]) for r in R}
pick=lambda d,p:np.stack([d[r][a,IX[p]] for r in R])      # text, head, (last)
def pred(p,j):
    D={w:pick(S[w],p)[...,0].sum(1)[j] for w in S};Nj=n[j].sum();mu=D['m'].sum()/Nj;v=np.mean([(D[w]**2).sum() for w in('r1','r2')])/Nj;sd=max(v-mu*mu,0)**.5
    m=np.concatenate([mar[R[i]] for i in j]);return 100*sum(g*(sg(m)-sg(m+mu+sd*x)) for x,g in zip(gh,gw)).sum()/len(j),mu,sd
def table(j):
    T={p:pred(p,j) for p in PL};q=dict(MODEL=[T[p][0] for p in PL],MU=[-T[p][1] for p in PL],SD=[T[p][2] for p in PL],SQ=[pick(I,p)[j].sum() for p in PL],ADD=[np.mean([(pick(S[w],p)[j]**2).sum() for w in('r1','r2')]) for p in PL]);return {k:np.array(v) for k,v in q.items()}
j0=np.arange(len(R));T=table(j0)
B=[[np.load(O+f'p103_KIVI_s{s}_{q}.npz') for q in('0-8','8-16','16-24','24-32')] for s in(0,1)]
for k in'GI': c=np.nanmean(np.stack([np.concatenate([z['st_'+k] for z in y]) for y in B]).sum(-1),(0,1,2)).reshape(768,5);T['old '+k]=np.array([c[a,IX[p]].sum() for p in PL])
print('texts',len(R),'sure tokens',int(N));print('plan    measured '+' '.join(f'{k:>9s}' for k in T))
for i,p in enumerate(PL): print(f'{p:7s} {me[i]:8.1f} '+' '.join(f'{T[k][i]:9.3g}' for k in T))
rho={k:spearmanr(v,me)[0] for k,v in T.items()};print('Spearman '+' '.join(f'{k} {v:.2f}' for k,v in rho.items()))
g=np.random.default_rng(116);bs=[table(g.integers(0,len(R),len(R))) for _ in range(500)];print('text bootstrap 95 %: '+' '.join(f'{k} [{np.percentile(x,2.5):.2f}, {np.percentile(x,97.5):.2f}]' for k in bs[0] for x in [[spearmanr(b[k],me)[0] for b in bs]]))
def ok(k): return rho[k]>=.8 and {PL[i] for i in np.argsort(T[k])[-2:]}=={'I7','G7'}
print('FROZEN:','ORDERS' if ok('MODEL') else 'FAILS','| same tokens, published kind (SQ):','ORDERS' if ok('SQ') else 'FAILS','| old prices:',{k:ok('old '+k) for k in'GI'})
