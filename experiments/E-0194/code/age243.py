"""age243.py (host): p118's check. A = H with the AGE of the error kept: damage rate of head h at width w after u writes d_w(u) = price x build-up curve (step 242); a head at width j whose rate has reached e goes on along j's curve if kept, and along w's curve from the point where w's rate is e (or w's level when it lies below) if cut. Cost of a cut = sum over the tokens left of the new rate less the kept one. Told: decisions that change against H and X, damage each queue makes under this same account"""
import sys;AR=sys.argv[1:];sys.argv=['x','d'];import numpy as np,mk243u as M,sched179 as S
ed=M.ed;WL=M.WL;B=np.array([S.B[i] for i in range(5)],float);ii=np.arange(768);NK=len(ed)-1
def Fx(q,x):   # q [768,4,K], x [768,4] -> integral of the piecewise constant curve from 0 to x
    L=np.clip(x[...,None]-ed[:-1],0,np.diff(ed));L[...,-1]+=np.maximum(0,x-ed[-1]);return (q*L).sum(-1)
def mk(st,q): return np.maximum(st[:,:4],1e-30)[...,None]*q/np.maximum((q*np.diff(ed)).sum(-1)+q[...,-1]*(M.LF-1536),1e-30)[...,None]*1.   # rate curve, whole horizon LF costs st
D=mk(M.xs,M.q)
def togo(D,cur,age,R):   # cost to go for every width; age [768] on the current curve
    e=np.where(cur<4,D[ii,np.minimum(cur,3),np.clip(np.searchsorted(ed,age,'right')-1,0,NK-1)],0.);A=ed[np.minimum((D<e[:,None,None]).sum(-1),NK)];lw=cur<4;A[ii[lw],cur[lw]]=age[lw];c=np.zeros((768,5));c[:,:4]=Fx(D,A+R)-Fx(D,A);return c,A
def solve(m_,p,T,rem):
    cur=np.full(768,4);age=np.zeros(768);cut=np.zeros(128,bool);D0=np.asarray(M.xk).T.ravel();s=float(S.UB);E=[];pn=None
    for n in S.grid(p,p+T):
        b=n//128
        if pn is not None: age[cur<4]+=n-pn
        pn=n
        while s+S.WIN+b*(S.B4-(S.SV*cut).sum())>m_:
            r=max(rem-n,1);c,A=togo(D,cur,age,r);a=~cut;a[64:]&=cut[:64];x=np.where(a,D0*r/M.LF/(S.SV*b),np.inf);j=int(x.argmin());fr=B[cur][:,None]-B[None];ra=np.where(fr>0,np.maximum(c-c[ii,cur][:,None],1e-30)/np.maximum(fr,1),np.inf);w=ra.argmin(1);y=ra[ii,w];i=int(y.argmin())
            if x[j]==np.inf and y[i]==np.inf: return [e for e in E if e[0]<n],n-1
            if y[i]<=x[j]: E.append((n,'s',i,WL[w[i]]));s-=B[cur[i]]-B[w[i]];age[i]=A[i,w[i]];cur[i]=w[i]
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T
def plan(r,cl,p):
    T=S.LIM[cl];m_=S.cap(r,cl,p);e=p+T
    for _ in range(4):
        E,g=solve(m_,p,T,e)
        if g==e: break
        e=g
    return E,g
def damage(E,end,p,D,xk):
    cur=np.full(768,4);age=np.zeros(768);t=E[0][0] if E else end;st=0.;kv=0.;rk=0.;Dk=np.asarray(xk).T.ravel()/M.LF;i=0
    while i<len(E):
        n=E[i][0];new={}
        while i<len(E) and E[i][0]==n:
            _,k,h,w=E[i];i+=1
            if k=='s': new[int(h)]=WL.index(int(w))
            else: rk+=Dk[h+(64 if w==2 else 0)]
        _,A=togo(D,cur,age,1)
        for h,w in new.items(): age[h]=A[h,w];cur[h]=w
        nx=E[i][0] if i<len(E) else end;L=nx-n;c,_=togo(D,cur,age,L);st+=c[ii,cur].sum();kv+=rk*L;age[cur<4]+=L
    return st,kv
if __name__=='__main__':
    p=1024;raw=M.R[:,:,:,0,:,:];cv=lambda T:np.maximum.accumulate((raw[T,...,0]/np.maximum(raw[T,...,1],1e-30)).mean(0)[:,::-1],2)
    for cl in('N4','N8'):
        for r in M.CP[cl]:
            P={'X':M.plan('X',r,cl,p),'H':M.plan('H',r,cl,p),'A':plan(r,cl,p)};n_=len({e for e in P['A'][0]});dif=lambda u,v:100*(1-len(set(map(lambda e:(e[0],e[1],int(e[2]),int(e[3])),u))&set(map(lambda e:(e[0],e[1],int(e[2]),int(e[3])),v)))/len(u));o=[]
            for a,(E,g) in P.items(): d=damage(E,g,p,D,M.xk);o.append((a,float(sum(d)*1e3),float(round(d[0]*1e3,3)),float(round(d[1]*1e3,3))))
            print(cl,r,'reach',[P[a][1]-p for a in P],'steps not in H: A %.0f %%, X %.0f %%'%(dif(P['A'][0],P['H'][0]),dif(P['X'][0],P['H'][0])),'| damage x 1000 all, state, KV',o,'| against X: H %+.1f %%, A %+.1f %%'%(100*(o[1][1]/o[0][1]-1),100*(o[2][1]/o[0][1]-1)),flush=True)
