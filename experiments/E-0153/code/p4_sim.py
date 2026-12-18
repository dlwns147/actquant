"""p4 step 5: p3's resolution simulation (same noise model, same score model), on the COMMON cells (21 plans, 480 cells, 4 seeds/item).
Args: set(all|noeq8) alpha1,alpha2,... nsim out.json . Truth = observed per-plan per-item rate on the common cells; rival = Eq. 8 2K."""
import sys; sys.path.insert(0,'code')
from p4_common import *
setn=sys.argv[1]; alphas=[float(x) for x in sys.argv[2].split(',')]; nsim=int(sys.argv[3]); outf=sys.argv[4]
d=build(); U=d.U21; n=120
pairs=[p for p in d.pairs if p[0] in U and p[1] in U]
if setn=='noeq8': pairs=[p for p in pairs if not(d.eq8built(p[0]) or d.eq8built(p[1]))]
plans=sorted({q for p in pairs for q in p}); pidx={p:i for i,p in enumerate(plans)}
RATE=np.zeros((len(plans),n)); 
for p in plans:
    s=np.zeros(n); c=np.zeros(n)
    for k in d.C21: i=d.ii[split(k)[0]]; s[i]+=d.cells[p][k]; c[i]+=1
    RATE[pidx[p]]=s/c
NS=np.full((len(plans),n),4)
PA=np.array([pidx[a] for a,b in pairs]); PB=np.array([pidx[b] for a,b in pairs])
XR=np.array([(d.score[a]['eq8_2k']-d.score[b]['eq8_2k'])*-1 for a,b in pairs])
theta=RATE.mean(1); tz=(theta-theta.mean())/theta.std()
def wspear(x,y,m):
    k=m>0; xs,ys,ms=x[k],y[k],m[k].astype(int); xr=np.repeat(xs,ms); yr=np.repeat(ys,ms)
    if len(set(xr))<2 or len(set(yr))<2: return np.nan
    return np.corrcoef(rankdata(xr),rankdata(yr))[0,1]
def simY(rng):
    it=rng.integers(0,n,n); r=RATE[:,it]; k=NS[:,it]; return (rng.binomial(k,r)/k).mean(1)*100
def boot_delta(xn,xr,y,rng,B=150):
    res=[]
    for _ in range(B):
        w=np.bincount(rng.integers(0,len(plans),len(plans)),minlength=len(plans)); mm=w[PA]*w[PB]
        if mm.sum()<10: continue
        res.append(wspear(xn,y,mm)-wspear(xr,y,mm))
    return np.nanpercentile(res,5)
R=[]
for ai,alpha in enumerate(alphas):
    rng=np.random.default_rng(1000+int(alpha*1000)); g=[];det=[];ce=[];rv=[]
    for _ in range(nsim):
        y=(lambda yp:yp[PA]-yp[PB])(simY(rng)); eps=rng.standard_normal(len(plans)); sn=alpha*tz+np.sqrt(1-alpha**2)*eps; xn=sn[PA]-sn[PB]
        rn=spearmanr(xn,y)[0]; rr=spearmanr(XR,y)[0]; g.append(rn-rr); rv.append(rr); ce.append(spearmanr(theta[PA]-theta[PB],y)[0]); det.append(boot_delta(xn,XR,y,rng)>0)
    R.append(dict(alpha=alpha,gain=float(np.mean(g)),det=float(np.mean(det)),ceil=float(np.mean(ce)),rival=float(np.mean(rv))))
json.dump(dict(set=setn,plans=len(plans),pairs=len(pairs),R=R),open(outf,'w'))
