"""pool203.py (step 203, CPU forecast, no claim): 32 texts share ONE memory pool against one cap a text. Texts: lengths of arm X at .60 (its natural lengths, censored at the target), the three classes mixed, a finished text is replaced at once.
Units, prices, bytes as sched179.py (state heads 8 > .. > 2 down their hull, KV heads 4 > 3 > 2, damage a token). Pool = 32 x cap. Arms: IX one cap a text, our queue | SX pool, ONE queue over all texts (lowest damage a freed byte anywhere) | SE pool, but every text must keep its own bytes at or under a common ceiling (equal bytes a text = water level) | SN pool, state 8 bit, KV of all heads 4 > 3 > 2, longest text first (PM-KVQ rule) | SW pool, one order of units for all texts (KV bytes at the mean length): every running text has the same widths
Read: nats of forecast damage a 1,000 tokens; share of steps where the pool is full with all at the lowest (a text would be cut)"""
import sys,json,numpy as np,sched179 as S
X,_=S.load(S.O+'p179h_k1');st,kv=S.prices(X,np.arange(32));m=np.ones((768,5),bool);B=S.B;W=S.W
sc,sf,sh=[],[],[]
for i in range(768):
    for a,b in S.hull(st[i],m[i]): sc.append(st[i,b]-st[i,a]);sf.append(B[a]-B[b]);sh.append(i)
sc,sf=np.array(sc),np.array(sf);sr=sc/sf                         # state steps: ratio rises inside a head (hull)
kc=np.concatenate([kv[:,0],kv[:,1]]);k1=np.maximum(kc[64:],kc[:64]) # 3 > 2 never before 4 > 3: ratio raised to at least the first step's
kr=np.concatenate([kc[:64],k1]);SV=float(S.SV[0]);assert (S.SV==SV).all();lo=96+768*B[0]
L=[]
for c in 'abc': L.append([(r['p'],r['n']) for r in json.load(open(S.F.D+f'E-0194/b/results/side_q179{c}60X.json'))['rows'].values()])
def sim(arm,cap,mix,N=32,steps=1500,seed=0,skip=300):
    g=np.random.default_rng(seed);draw=lambda:L[(c:=mix[g.integers(len(mix))])][g.integers(400)];A=[list(draw()) for _ in range(N)];t=np.array([g.integers(1,a[1]) for a in A]);ls=np.zeros(N);lk=np.zeros(N);wn=np.full(N,4);dmg=tok=full=0.;pk=[]
    lam_s=np.zeros(N);cutk=np.zeros((N,128),bool)
    def mem(ls_,ck): # bytes a text
        nb=(np.array([a[0] for a in A])+t)//128
        return S.UB-np.array([sf[sr<=l].sum() for l in ls_])+S.WIN+nb*(S.B4-SV*ck.sum(1)),nb
    for q in range(steps):
        nb=(np.array([a[0] for a in A])+t)//128;M=cap*N
        R=np.sort(sr);CF=np.concatenate([[0],np.cumsum(sf[np.argsort(sr)])]);freed=lambda l:CF[np.searchsorted(R,l,side='right')]
        def total(l,per=None):
            l=np.broadcast_to(l,(N,));a=np.maximum(lam_s,l);ck=cutk|(kr[None]<=l[:,None]*(np.full(N,max(nb.mean(),1e-9)) if arm=='SW' else np.maximum(nb,1e-9))[:,None]*SV);return S.UB-freed(a)+S.WIN+nb*(S.B4-SV*ck.sum(1)),a,ck
        hi=1.0;big=1e6
        if arm in('SX','SW'):
            b,a,ck=total(0.)
            if b.sum()>M:
                u,v=-20.,6.
                if total(10.**v)[0].sum()>M: u=v;full+=q>=skip
                else:
                    for _ in range(40):
                        z=(u+v)/2
                        if total(10.**z)[0].sum()>M: u=z
                        else: v=z
                b,a,ck=total(10.**v)
        elif arm in('IX','SE'):
            def at(C):
                u=np.full(N,-20.);v=np.full(N,6.);ok=total(0.)[0]<=C
                for _ in range(40):
                    z=(u+v)/2;o=total(10.**z)[0]>C;u=np.where(o,z,u);v=np.where(o,v,z)
                return total(np.where(ok,0.,10.**v))
            if arm=='IX': b,a,ck=at(cap);full+=(q>=skip)*(b>cap).mean()
            else:
                b,a,ck=total(0.)
                if b.sum()>M:
                    u,v=1e6,b.max()
                    for _ in range(25):
                        z=(u+v)/2
                        if at(z)[0].sum()>M: v=z
                        else: u=z
                    b,a,ck=at(u);full+=(q>=skip)*(b.sum()>M)
        else:
            a=lam_s;f=lambda:S.UB+S.WIN+nb*S.B4*0+nb*np.array([S.B4 if w==4 else S.B4-64*SV*(4-w) for w in wn])
            while f().sum()>M and (wn>2).any(): k=int(np.where(wn>2,nb*1e3+wn,-1).argmax());wn[k]-=1
            b=f();full+=(q>=skip)*(b.sum()>M);ck=np.stack([np.r_[np.full(64,w<4),np.full(64,w<3)] for w in wn])
        lam_s,cutk=np.array(a,float),ck
        if q>=skip: dmg+=128*(np.array([sc[sr<=l].sum() for l in lam_s])+(ck*kc[None]).sum(1)).sum();tok+=128*N;pk.append(b.sum()/N)
        t+=128
        for i in range(N):
            if t[i]>=A[i][1]: A[i]=list(draw());t[i]=1;lam_s[i]=0;cutk[i]=False;wn[i]=4
    return 1e3*dmg/tok,100*full/(steps-skip),np.mean(pk)/1e6
from multiprocessing import Pool
J=[(nm,mix,r) for nm,mix in(('8K class',[1]),('4K+8K+16K',[0,1,2])) for r in(.5,.45,.4,.35)]
def job(j):
    nm,mix,r=j;full=np.mean([(S.LIM[k]//128-1)*S.B4+S.UB+S.WIN for k in np.array(['N4','N8','N16'])[mix]]);return nm+f' cap a text {r*full/1e6:.1f} MB (r {r}) | '+' | '.join(f'{a} '+'{:.3f} nats/1k, full {:.1f} %, {:.1f} MB'.format(*sim(a,r*full,mix)) for a in('SX','SW','SN'))
if __name__=='__main__':
    with Pool(8) as P:
        for o in P.imap(job,J): print(o,flush=True)
