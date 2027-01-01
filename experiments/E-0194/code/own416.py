"""own416.py (host, files only; step 416): HOW MUCH is lost by one list for all texts? Written before its output was seen.
Prices of step 179 on file by text: 32 texts x 3 starting tokens (early, middle, late), 768 heads x 5 widths and 64 KV units x 2 steps, each over the 2,048 tokens that follow (price = half max(I, S)).
For text i, one queue (sched179.solve, same cap .50, menu, reach) under the prices of: POOL = the 31 other texts (what a deployed list knows); EARLY = text i at its first start alone; MIX = geometric mean of POOL and EARLY; OTHER = one other text alone at all three starts (what noise of a single text costs); ORACLE = text i at the middle and late starts, the very prices it is judged by (optimistic: no rule of this kind, seen or not, forecasts lower up to greedy's 1 %).
Judge: forecast damage under text i's own middle + late prices, summed over the tokens all queues reach, share of texts still running as weight. Ratio to POOL = geometric mean over texts, text bootstrap 95 %.
RULE  ORACLE / POOL > .85 at both lengths = NO ROOM by text: one list is enough, line dead without a GPU run. ORACLE <= .85 and EARLY or MIX <= .90 with the interval below 1 = measured in KL next (real gradual queues, given texts). Else = room that the text's past does not show; told so, one look at what the early price misses, no run.
LIMITS  a forecast, additive prices; same maths and puzzle texts; GGA's head order is not used here, only our prices. Forecast of the lead: ORACLE .7, EARLY 1.0, MIX .9."""
import sys,numpy as np,sched179 as S
x,s=S.load(S.O+'p179h_k1');assert s['sha']=='faa03ceb927642cb';m=S.menu('cells_all.npz',[]);g=np.random.default_rng(0)
def pr(t,z):
    f=lambda a,b:np.maximum(x[a][np.ix_(t,z)].mean((0,1)),x[b][np.ix_(t,z)].mean((0,1)))/2048
    s=f('sI','sS');s=s-s[:,4:];return np.maximum(np.maximum.accumulate(s[:,::-1],1)[:,::-1],0),f('kI','kS')
def mix(a,b): return tuple(np.sqrt(u*v*(u.sum()/max(v.sum(),1e-30))) for u,v in zip(a,b))
B=g.integers(32,size=(20000,32));ci=lambda r:'%.3f [%.3f, %.3f]'%(np.exp(r.mean()),*np.exp(np.percentile(r[B].mean(1),(2.5,97.5))))
P0=pr(np.arange(32),[0,1,2])
rk=lambda a:np.argsort(np.argsort(a))
c=[[np.corrcoef(rk(pr([i],[0])[0][:,0]),rk(pr([j],[1,2])[0][:,0]))[0,1] for j in range(32)] for i in range(32)];c=np.array(c);k=[[np.corrcoef(rk(pr([i],[0])[1].ravel()),rk(pr([j],[1,2])[1].ravel()))[0,1] for j in range(32)] for i in range(32)];k=np.array(k);o=~np.eye(32,dtype=bool)
print('rank correlation of a text\'s early prices with later ones: heads at 2 bit, own %.3f another text %.3f | KV own %.3f another %.3f'%(np.diag(c).mean(),c[o].mean(),np.diag(k).mean(),k[o].mean()))
for cl in('N4','N8'):
    T=S.LIM[cl];SU=S.PR.surv(cl,T);p=200;M=S.cap(.5,cl,p);R={a:[] for a in('EARLY','MIX','OTHER','ORACLE')};sh=[];re=[]
    for i in range(32):
        r=np.array([j for j in range(32) if j!=i]);J=pr([i],[1,2]);pool=pr(r,[0,1,2]);e=pr([i],[0]);Q=dict(POOL=pool,EARLY=e,MIX=mix(pool,e),OTHER=pr([int(g.choice(r))],[0,1,2]),ORACLE=J);D={}
        for a,q in Q.items(): E,z=S.solve('Q',M,p,T,*q,m,0);D[a]=(S.rates(E,p,T,*J)*SU,z-p)
        n=min(v[1] for v in D.values());v={a:d[:,:n].sum() for a,(d,_) in D.items()};sh.append(D['POOL'][0][0,:n].sum()/v['POOL']);re.append([z for _,z in D.values()])
        for a in R: R[a].append(np.log(v[a]/v['POOL']))
    re=np.array(re);print(cl,'.50: damage / POOL',{a:ci(np.array(v)) for a,v in R.items()},'| texts below 1',{a:int((np.array(v)<0).sum()) for a,v in R.items()},'| state share of POOL damage %.2f'%np.mean(sh),'| reach',re.min(0),re.max(0),flush=True)
