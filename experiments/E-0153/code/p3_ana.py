"""p3 steps 2-3: metric + resolution on the LOCKED set. Reads results/p3_lock.json (checks sha), writes results/p3_ana.json / p3_ana.txt"""
import json, hashlib, sys, itertools, numpy as np, torch, collections
from scipy.stats import spearmanr
from multiprocessing import Pool
L=json.load(open('results/p3_lock.json')); h=L.pop('sha256_of_body_without_this_field')
assert hashlib.sha256(json.dumps(L,sort_keys=True).encode()).hexdigest()==h, 'lock changed'
pl=L['plans']; ITEMS=L['items']; ii={x:i for i,x in enumerate(ITEMS)}
# scores (same formulas as p1 score.py)
C=torch.load('/SSD/actquant_rloop/E-0128/p52/calib152.pt',weights_only=False); cost=C['cost'].numpy().astype(float); widx={w:i for i,w in enumerate(C['widths'])}
z=np.load('/SSD/actquant_rloop/E-0128/p29_decay.npz',allow_pickle=True); dt=z['dt_bias'].astype(float); sp=np.where(dt>20,dt,np.log1p(np.exp(np.minimum(dt,20))))
lw=np.log(np.maximum((1/(np.exp(z['A_log'].astype(float))*sp)).reshape(-1),1.0001))
SCORE={}
for pid,p in pl.items():
    b=np.array(p['bits']); c=cost[np.arange(768),[widx[int(x)] for x in b]]
    SCORE[pid]=dict(eq8=float(c.sum()),worst=float(c.max()),n2=int((b==2).sum()),lm=float((lw*b).sum()/lw.sum()))
RIV={'Eq8_2K':('eq8',-1),'worst_head_Eq8':('worst',-1),'longmem_width':('lm',+1),'n_2bit_heads':('n2',-1)}
def cellmat(pid):
    """per-plan array [item, seed] with nan for missing"""
    seeds=sorted({k.rsplit('|',1)[1] for k in pl[pid]['cells']}); si={s:j for j,s in enumerate(seeds)}
    M=np.full((len(ITEMS),len(seeds)),np.nan)
    for k,v in pl[pid]['cells'].items():
        a,s=k.rsplit('|',1); M[ii[a],si[s]]=v
    return seeds,M
def pairdiff(A,B):
    """item-level paired diff over shared (item,seed) cells -> per-item mean diff (nan if none)"""
    sa,Ma=CM[A]; sb,Mb=CM[B]; common=[s for s in sa if s in sb]
    if not common: return None
    Xa=Ma[:,[sa.index(s) for s in common]]; Xb=Mb[:,[sb.index(s) for s in common]]
    d=Xa-Xb; return np.nanmean(np.where(np.isnan(d),np.nan,d),axis=1)
CM={pid:cellmat(pid) for pid in pl}
def build(pairs):
    out=[]
    for A,B in pairs:
        d=pairdiff(A,B)
        if d is None: continue
        d=d[~np.isnan(d)]
        if len(d)<20: continue
        out.append((A,B,d.mean()*100,d.std(ddof=1)/np.sqrt(len(d))*100))
    return out
PR=build(L['pairs_7MB'])
def sdiff(A,B,key,sg): return (SCORE[A][key]-SCORE[B][key])*sg
def metrics(prs,key,sg,excl=None):
    prs=[p for p in prs if excl is None or not(excl(p[0]) or excl(p[1]))]
    x=np.array([sdiff(a,b,key,sg) for a,b,_,_ in prs]); y=np.array([d for _,_,d,_ in prs]); zz=np.array([d/s if s>0 else 0 for _,_,d,s in prs])
    rho=spearmanr(x,y)[0] if len(set(x))>1 else float('nan')
    dec=np.abs(zz)>2; ok=(np.sign(x)==np.sign(y))&(x!=0)
    return rho,int((ok&dec).sum()),int((dec&(x!=0)).sum()),len(prs)
def bootstrap(prs,key,sg,B=2000,seed=0,fn=None):
    rng=np.random.default_rng(seed); plans=sorted({p for a,b,_,_ in prs for p in (a,b)}); idx={p:i for i,p in enumerate(plans)}
    pa=np.array([idx[a] for a,_,_,_ in prs]); pb=np.array([idx[b] for _,b,_,_ in prs]); y=np.array([d for _,_,d,_ in prs])
    x=np.array([sdiff(a,b,key,sg) for a,b,_,_ in prs]); out=[]
    for _ in range(B):
        w=np.bincount(rng.integers(0,len(plans),len(plans)),minlength=len(plans)); m=w[pa]*w[pb]   # pair weight = product of plan multiplicities
        if m.sum()<10: continue
        out.append(wspear(x,y,m))
    return np.array(out)
def wspear(x,y,m):
    from scipy.stats import rankdata
    k=m>0; xs,ys,ms=x[k],y[k],m[k].astype(float)
    # weighted spearman via repeated ranks (weights = integer multiplicities)
    xr=np.repeat(xs,ms.astype(int)); yr=np.repeat(ys,ms.astype(int))
    if len(set(xr))<2 or len(set(yr))<2: return np.nan
    return np.corrcoef(rankdata(xr),rankdata(yr))[0,1]
def lopo(prs,key,sg):
    plans=sorted({p for a,b,_,_ in prs for p in (a,b)}); r=[]
    for q in plans:
        rr=metrics([p for p in prs if q not in p[:2]],key,sg)[0]; r.append(rr)
    return min(r),max(r)
EQ8B=lambda p: pl[p]['builder_class'] in ('Eq8-2K','Eq8-other-corpus')
out={'n_plans':len({p for a,b,_,_ in PR for p in (a,b)}),'n_pairs':len(PR),'n_plans_7MB_locked':sum(1 for p in pl.values() if p['set']=='7MB')}
lines=[f"plans in pairs {out['n_plans']}, pairs {out['n_pairs']}, decisive(|z|>2) {sum(1 for _,_,d,s in PR if s>0 and abs(d/s)>2)}"]
BS={}
for name,(k,sg) in RIV.items():
    for tag,ex in (('all',None),('without-Eq8-built',EQ8B)):
        rho,ok,n,np_=metrics(PR,k,sg,ex)
        sub=[p for p in PR if ex is None or not(ex(p[0]) or ex(p[1]))]
        bs=bootstrap(sub,k,sg); lo,hi=np.nanpercentile(bs,[2.5,97.5]); lp=lopo(sub,k,sg)
        out[f'{name}|{tag}']=dict(rho=rho,sign_ok=ok,sign_n=n,pairs=np_,plan_boot_ci=[lo,hi],lopo=lp,plans=len({p for a,b,_,_ in sub for p in (a,b)}))
        lines.append(f'{name:15s} {tag:18s} Spearman {rho:+.3f} plan-bootstrap [{lo:+.3f},{hi:+.3f}] LOPO [{lp[0]:+.3f},{lp[1]:+.3f}] sign {ok}/{n} pairs {np_}')
        if tag=='all': BS[name]=bs
# paired bootstrap differences between rivals (same resamples)
rng_names=list(RIV)
def bs_matrix(prs):
    rng=np.random.default_rng(1); plans=sorted({p for a,b,_,_ in prs for p in (a,b)}); idx={p:i for i,p in enumerate(plans)}
    pa=np.array([idx[a] for a,_,_,_ in prs]); pb=np.array([idx[b] for _,b,_,_ in prs]); y=np.array([d for _,_,d,_ in prs])
    X={n:np.array([sdiff(a,b,*RIV[n]) for a,b,_,_ in prs]) for n in RIV}; R=[]
    for _ in range(2000):
        w=np.bincount(rng.integers(0,len(plans),len(plans)),minlength=len(plans)); m=w[pa]*w[pb]
        R.append([wspear(X[n],y,m) for n in RIV])
    return np.array(R)
M=bs_matrix(PR); names=list(RIV)
for i,j in ((0,2),(0,1),(1,2)):
    dlt=M[:,i]-M[:,j]; lines.append(f'plan-bootstrap Spearman({names[i]}) - Spearman({names[j]}): median {np.nanmedian(dlt):+.3f} 95% [{np.nanpercentile(dlt,2.5):+.3f},{np.nanpercentile(dlt,97.5):+.3f}]')
    out[f'diff|{names[i]}-{names[j]}']=[float(np.nanmedian(dlt)),float(np.nanpercentile(dlt,2.5)),float(np.nanpercentile(dlt,97.5))]
# secondary 9 MB
sec=L['secondary']; SP=build(sec['pairs']); nm={v:k for k,v in sec['plans'].items()}
lines.append('SECONDARY 9 MB (D82, DG82, DW82): '+'; '.join(f"{nm[a]}-{nm[b]}: acc diff {d:+.2f} se {s:.2f}; Eq8 says {'A' if sdiff(a,b,'eq8',-1)>0 else 'B'}; longmem says {'A' if sdiff(a,b,'lm',1)>0 else 'B'}; worst says {'A' if sdiff(a,b,'worst',-1)>0 else 'B'}" for a,b,d,s in SP))
# ---------- resolution
best=max(RIV,key=lambda n:out[f'{n}|all']['rho']); lines.append('best rival on all pairs: '+best)
# per-plan per-item rate matrix and seed counts
plans=sorted({p for a,b,_,_ in PR for p in (a,b)}); pidx={p:i for i,p in enumerate(plans)}
RATE=np.zeros((len(plans),len(ITEMS))); NS=np.zeros((len(plans),len(ITEMS)),int)
for p in plans:
    s,Mx=CM[p]; RATE[pidx[p]]=np.nanmean(Mx,axis=1); NS[pidx[p]]=np.sum(~np.isnan(Mx),axis=1)
RATE=np.nan_to_num(RATE,nan=np.nanmean(RATE)); NS=np.maximum(NS,1)
PA=np.array([pidx[a] for a,_,_,_ in PR]); PB=np.array([pidx[b] for _,b,_,_ in PR])
XR=np.array([sdiff(a,b,*RIV[best]) for a,b,_,_ in PR])
theta=RATE.mean(1); tz=(theta-theta.mean())/theta.std()
def simY(rng):
    it=rng.integers(0,len(ITEMS),len(ITEMS)); r=RATE[:,it]; n=NS[:,it]
    return (rng.binomial(n,r)/n).mean(1)*100     # plan mean accuracy under item resample + seed noise (shared item draw)
def ydiff(yp): return yp[PA]-yp[PB]
def boot_delta(xn,xr,y,rng,B=150):
    m=np.zeros(len(plans),int); res=[]
    for _ in range(B):
        w=np.bincount(rng.integers(0,len(plans),len(plans)),minlength=len(plans)); mm=w[PA]*w[PB]
        if mm.sum()<10: continue
        res.append(wspear(xn,y,mm)-wspear(xr,y,mm))
    res=np.array(res); return np.nanpercentile(res,5)   # one-sided 95 %
def job(args):
    alpha,seed,nsim=args; rng=np.random.default_rng(seed); gains=[]; det=[]; ceil=[]
    for _ in range(nsim):
        yp=simY(rng); y=ydiff(yp)
        eps=rng.standard_normal(len(plans)); sn=alpha*tz+np.sqrt(1-alpha**2)*eps; xn=sn[PA]-sn[PB]
        rn=spearmanr(xn,y)[0]; rr=spearmanr(XR,y)[0]; gains.append(rn-rr); ceil.append(spearmanr(theta[PA]-theta[PB],y)[0])
        det.append(boot_delta(xn,XR,y,rng)>0)
    return alpha,np.mean(gains),np.mean(det),np.mean(ceil)
if __name__=='__main__':
    alphas=[0.3,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.98,1.0]
    with Pool(8) as P: R=P.map(job,[(a,100+i,40) for i,a in enumerate(alphas)])
    lines.append('RESOLUTION (best rival %s; score = alpha*true plan accuracy z + noise; per-alpha 40 sims x 150 plan-bootstrap, one-sided 95%%):'%best)
    for a,g,d,c in R: lines.append(f'  alpha {a:.2f}: mean gain over rival {g:+.3f}, detection rate {d:.2f}, perfect-score Spearman {c:.3f}')
    ceil=float(np.mean([r[3] for r in R])); gs=np.array([r[1] for r in R]); ds=np.array([r[2] for r in R])
    ok=[g for g,d in zip(gs,ds) if d>=0.8]; mdg=min(ok) if ok else None
    if mdg is None: mdg=float('nan')
    lines.append(f'ceiling (perfect score vs noisy accuracy): {ceil:.3f}; rival {best} observed {out[best+"|all"]["rho"]:.3f}; ceiling - rival {ceil-out[best+"|all"]["rho"]:.3f}; smallest simulated gain with >=80%% power: {mdg:.3f}')
    out.update(best=best,ceiling=ceil,min_detectable_gain=None if np.isnan(mdg) else float(mdg),power=[[float(x) for x in r] for r in R])
    json.dump(out,open('results/p3_ana.json','w'),default=float,indent=1); open('results/p3_ana.txt','w').write('\n'.join(lines)+'\n'); print('\n'.join(lines))
