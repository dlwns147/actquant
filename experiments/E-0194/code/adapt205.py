"""adapt205.py (step 205, CPU, no GPU): is the price of a unit a property of the TEXT? If so a price updated while the text is written beats the fixed calibration price.
32 texts x 3 places (p164h / p179h). For a text: plan made with a price, damage counted with the SAME text's price at the LATER places (2, 3), others unseen. Prices: MEAN of the 31 other texts (today) | OWN place 1 only | MIX geometric, weight l | ORACLE the text's own later places (upper bound, optimistic).
max(I, S) as in the method, and I alone (sum of squares, less noisy). Queue = sched179's hull + greedy; damage at fixed freed bytes of state + KV (r = .5, .6; b blocks written)."""
import numpy as np,sched179 as S
x,_=S.load(S.O+'p179h_k1');B=S.B;W=S.W
def pr(t,p,kind):      # t texts, p places
    f=lambda a,b:(np.maximum(x[a][np.ix_(t,p)].mean((0,1)),x[b][np.ix_(t,p)].mean((0,1))) if kind=='max' else x[a][np.ix_(t,p)].mean((0,1)))/2048
    s=f('sI','sS');s=np.maximum.accumulate(s[:,::-1],1)[:,::-1];s=np.maximum(s-s[:,4:],0);k=f('kI','kS');return s,k
def steps(s,k,b):
    o=[]
    for h in range(768):
        i=4;last=0.
        while i>0:
            r=[(s[h,j]-s[h,i])/(B[i]-B[j]) for j in range(i)];j=int(np.argmin(r));last=max(last,r[j]);o.append((last,0,h,i,j));i=j
    for u in range(64):
        a=k[u,0]/(4096*b);c=max(a,k[u,1]/(4096*b));o+=[(a,1,u,0,1),(c,1,u,1,2)]
    return sorted(o)
def dam(plan,s,k,b,need):
    fr=0.;d=0.
    for _,q,u,i,j in plan:
        if fr>=need: break
        if q: d+=k[u,i];fr+=4096*b
        else: d+=s[u,j]-s[u,i];fr+=B[i]-B[j]
    return d
def rk(a): return a.argsort().argsort()
CELL=[(b,f) for b in(32,88,184) for f in(.35,.65,.9)]      # blocks written; share of all bytes that can be freed
allp=[0,1,2];late=[1,2];out={}
for kind in('max','I'):
    R={}
    for t in range(32):
        oth=[u for u in range(32) if u!=t];m=pr(oth,allp,kind);own=pr([t],[0],kind);tr=pr([t],late,kind);e=1e-9
        for b,f in CELL:
            need=f*(768*(B[4]-B[0])+64*8192*b);P=dict(mean=m,own=own,oracle=tr)
            for l in(.1,.25,.5): P[f'mix{l}']=tuple(np.exp((1-l)*np.log(q+e)+l*np.log(w+e)) for q,w in zip(m,own))
            for n,(s,k) in P.items(): R.setdefault(n,[]).append(dam(steps(s,k,b),*tr,b,need))
    M=np.array(R['mean']).reshape(32,-1);print(f'price {kind}: damage against the MEAN price, sum over texts; per cell (blocks, share freed) {CELL}')
    for n,v in R.items():
        v=np.array(v).reshape(32,-1);g=np.random.default_rng(0).integers(0,32,(4000,32));q=v.sum(1)/1;w=M.sum(1);ci=np.percentile(q[g].sum(1)/w[g].sum(1),(2.5,97.5));print(f'  {n:8s} {v.sum()/M.sum():.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | cells',(v.sum(0)/M.sum(0)).round(3).tolist(),f'| better in {int((q<w).sum())} of 32')
    L=lambda q,i:np.log(np.concatenate([q[0][:,0],q[1][:,1]])+1e-9)
    z=np.stack([[L(pr([t],[p],kind),0) for p in allp] for t in range(32)]);r=z-z.mean((0,1));c=lambda a,b:np.mean([np.corrcoef(a[i],b[i])[0,1] for i in range(32)])
    print('  log price of 2 bit, part left after the mean over texts: same text, places 1 and 3 r =',round(c(r[:,0],r[:,2]),3),'| other text',round(np.mean([np.corrcoef(r[i,0],r[(i+7)%32,2])[0,1] for i in range(32)]),3),'| sd a unit across texts',round(float(z.mean(1).std(0).mean()),2),'| sd of the mean across units',round(float(z.mean((0,1)).std()),2))
