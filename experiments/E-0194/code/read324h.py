"""read324h.py = on hy324h.py's files; read324g.py = read324f.py on hy324g.py's files + the tau = 0 control of the same FP32 pass and the pooled ratio (p167; told beside, the frozen gate is unchanged). read324f.py KEY (host): step 324 f, rules in plan.md line 1 (added 12-31 08:32, before any output)"""
import json,sys,glob,itertools,numpy as np
from scipy.stats import spearmanr as sp
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';K=sys.argv[1];SW=[8,6,4,3,2];M={};A={};B={};J={};lev=[];S0={}
for i in range(4):
    z=np.load(D+f'E-0194/b/hy322a_{K}_{i}.jsonl.kl.npz');s=json.load(open(D+f'E-0191/specs/hy322a_{K}_{i}.json'))
    for r,k in zip(s['rows'],z['kl']): M[r['rid']]=np.array([k[j].mean() for b in SW for j,a in enumerate(s['arms']) if a==[b,9]],float)
    z=np.load(D+f'E-0194/b/pr322l_{K}_{i}.jsonl.price.npz')
    for t,r in enumerate(z['rids']): B[str(r)]=np.mean([.5*z[f'sp_{t}_{d}'][:,:,0].astype(float).sum(-1)**2/3069 for d in range(8)],0)
f=lambda v:' '.join('%.3g'%y for y in v)
for p in sorted(glob.glob(D+f'E-0194/b/pi324_{K}_*.jsonl.fih.npz')):
    z=np.load(p)
    for i,t in enumerate(z['rids']):
        t=str(t);A[t]=z[f'fi_{i}'];q=A[t].sum((0,1));F=json.loads(str(z[f'F_{i}']));lev.append(M[t][1:4]/q[1:4]);h=A[t][...,2].ravel();S0[t]=z[f'sp0_{i}'];print(t,'| tau 0, FP32',f(S0[t].sum((0,1))),'| BF16 on file',f(B[t].sum((0,1))),'| measured',f(M[t]),'| injected',f([F[f'all|{b}|1']/3072 for b in SW]),'| price',f(q),'| measured / price',f(M[t]/q),'| two nodes 4 bit %.3g'%z[f'g4_{i}'].sum(),'| dearest 4 bit',[(int(x//A[t].shape[1]),int(x%A[t].shape[1]),round(h[x]/h.sum(),2)) for x in np.argsort(-h)[:4]])
R=list(A);n=len(R);a_=np.stack([A[r] for r in R]);b_=np.stack([B[r] for r in R]);rk=[]
for w,b in enumerate(SW):
    h=[];s=[]
    for c in itertools.combinations(range(1,n),n//2-1):
        a=[0,*c];o=[x for x in range(n) if x not in a];h.append(sp(a_[a].mean(0)[...,w].ravel(),a_[o].mean(0)[...,w].ravel())[0]);s.append(sp(b_[a].mean(0)[...,w].ravel(),b_[o].mean(0)[...,w].ravel())[0])
    rk.append(np.mean(h));print(b,'bit: halves agree %.3f (stored-path %.3f), with stored-path %.3f'%(rk[-1],np.mean(s),sp(a_.mean(0)[...,w].ravel(),b_.mean(0)[...,w].ravel())[0]))
lev=np.array(lev);k=int(((lev>=.5)&(lev<=2)).all(1).sum());print('FROZEN: level at 6, 4, 3 bit',k,'of',n,'(6 asked) | order at 4 bit %.3f (.90 asked) ->'%rk[2],'USABLE' if k>=6 and rk[2]>=.9 else 'NOT usable')

for nm,X in(('1/3 of the path',A),('tau 0 same pass',S0),('tau 0 BF16 on file',B)):
    for w,rs in(('all',R),('without counters',[r for r in R if not r.startswith('cnt')])): print(nm,w,'pooled measured / price',f(sum(M[r] for r in rs)/sum(X[r].sum((0,1)) for r in rs)))
print('head rank, tau 0 against 1/3, 4 bit %.3f'%sp(np.mean([S0[r] for r in R],0)[...,2].ravel(),a_.mean(0)[...,2].ravel())[0])
