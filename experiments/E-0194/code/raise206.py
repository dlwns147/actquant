"""raise206.py (step 206, CPU): may a state head go UP again? KV that was cut is lost, a state head is rewritten at every token and its error dies out, so a cut state can be raised. A KV unit's cut frees 4,096 B x blocks written, so its price a byte falls as the text grows; a state head's does not: state cut early may be worth raising later.
MONO = our greedy, nothing goes up | UP = at every 128 tokens the state is chosen again (up or down) and KV only goes down | FREE = everything chosen again at every 128 tokens (lower bound, not realisable). Same prices, caps, survival; plan on 16 texts, priced on the other 16, both ways. Healing is taken as immediate, so UP is an UPPER bound of the gain."""
import numpy as np,sched179 as S
x,_=S.load(S.O+'p179h_k1');B=S.B;W=S.W;PR=S.PR
def pr(t): s,k=S.prices(x,t);return s,np.maximum(k,0)
def st(s):
    o=[]
    for h in range(768):
        i=4;l=0.
        while i>0:
            r=[(s[h,j]-s[h,i])/(B[i]-B[j]) for j in range(i)];j=int(np.argmin(r));l=max(l,r[j]);o.append((l,h,i,j));i=j
    o.sort();return o
def run(kind,A,E,M,T,su,p=128):
    s,k=A;se,ke=E;o=st(s);pe=np.array([q[0] for q in o]);fb=np.array([B[q[2]]-B[q[3]] for q in o]);de=np.array([se[q[1],q[3]]-se[q[1],q[2]] for q in o]);da=np.array([s[q[1],q[3]]-s[q[1],q[2]] for q in o]);cf=np.r_[0,fb.cumsum()];cd=np.r_[0,de.cumsum()];ca=np.r_[0,da.cumsum()];top=96+768*B[4]
    lv=np.zeros(64,int);i=0;rate=np.zeros(T);up=0;n=p;hi=0
    c2=np.maximum(k[:,1],k[:,0])
    while n<p+T:
        b=n//128;need=lambda:top-cf[i]+S.WIN+b*(S.B4-4096.*lv.sum())-M
        if kind=='FREE': lv[:]=0
        if kind!='MONO': i=0
        if kind=='UP':      # KV level by level as cheap as possible, state fills the rest: try adding KV cuts while the total (planned) damage falls
            def cost(L): r=top+S.WIN+b*(S.B4-4096.*L.sum())-M;j=int(np.searchsorted(cf,r-1e-6)) if r>0 else 0;return (np.inf,0) if j>=len(cf) else (ca[j]+sum(k[u,:L[u]].sum() for u in range(64)),j)
            best=cost(lv)
            while 1:
                q=np.where(lv==0,k[:,0],np.where(lv==1,c2,np.inf));u=int(q.argmin())
                if q[u]==np.inf: break
                L=lv.copy();L[u]+=1;c=cost(L)
                if c[0]<best[0] or best[0]==np.inf: lv,best=L,c
                else: break
            if best[0]==np.inf: break
            up+=max(0,hi-best[1]);i=hi=best[1]
        else:
            end=False
            while need()>0:
                q=np.where(lv==0,k[:,0],np.where(lv==1,c2,np.inf))/(4096*b);u=int(q.argmin());y=pe[i] if i<len(pe) else np.inf
                if q[u]==np.inf and y==np.inf: end=True;break
                if y<q[u]: i+=1
                else: lv[u]+=1
            if end: break
        m=128-n%128;m=min(m,p+T-n);rate[n-p:n-p+m]=cd[i]+sum(ke[u,:lv[u]].sum() for u in range(64));n+=m
    return rate,n-p,up,i
if __name__=='__main__':
    H=[np.arange(16),np.arange(16,32)]
    for r in(.5,.6):
        for c in('N4','N8','N16'):
            T=S.LIM[c];su=PR.surv(c,T);M=S.cap(r,c,128);v={k:[] for k in('MONO','UP','FREE')}
            for a,b in((0,1),(1,0)):
                A,E=pr(H[a]),pr(H[b]);z={k:run(k,A,E,M,T,su) for k in v};R=min(q[1] for q in z.values())
                for k in v: v[k].append(((z[k][0][:R]*su[:R]).sum(),z[k][1],z[k][2],z[k][3]))
            m=np.mean(v['MONO'],0);print(f'.{int(r*100)} {c:3s}',' | '.join(f'{k} damage {np.mean(q,0)[0]:6.2f} ({np.mean(q,0)[0]/m[0]:.3f}) reach {np.mean(q,0)[1]:.0f} state steps raised {np.mean(q,0)[2]:.0f} at end {np.mean(q,0)[3]:.0f}' for k,q in v.items()),flush=True)
