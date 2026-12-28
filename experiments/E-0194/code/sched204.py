"""sched204.py (step 204, CPU forecast): a state head goes down in BITS or in QUEUE LENGTH, KV as in sched179.py (same caps, prices, survival). damage(h, w, K) = price (h, w) at K = 8 x read error(h, w, K) / read error(h, w, 8) of queue204.py. Options chosen on text A, priced on text B, and back.
Arms: X queue of 8 always (today) | G one K a width for all heads, the best such table | H K a head"""
import sys,itertools,json,numpy as np,sched179 as S
KS=(0,2,4,8,16);W=S.W;R=[np.load(f) for f in sys.argv[1:3]];x,_=S.load(S.O+'p179h_k1');t=np.arange(32)
f=lambda a,b:np.maximum(x[a][t].mean((0,1)),x[b][t].mean((0,1)))/2048
raw=np.maximum.accumulate(f('sI','sS')[:,::-1],1)[:,::-1];kv=f('kI','kS')          # raw: price against the exact state, monotone in the width, 8 bit not taken off
rat=[np.stack([np.stack([r[f'{w}|{K}|rabs']/np.maximum(r[f'{w}|8|rabs'],1e-300) for K in KS],-1) for w in W],1) for r in R]   # [768, width, K], pooled over the text
BY=np.array([[S.K9.c(w)+264*(K-8) for K in KS] for w in W],float)
D=[raw[:,:,None]*np.clip(q,0,1e3) for q in rat];kc=np.concatenate([kv[:,0],np.maximum(kv[:,1],0)]);SV=float(S.SV[0])
def path(d,ok):      # one head: greedy hull from the best start (least damage; among equals least bytes) down
    B=BY.ravel();v=np.where(ok,d,np.inf).ravel();i=int(np.lexsort((B,v))[0]);o=[(i,0.,0.)]
    while 1:
        c=np.where((B<B[i])&np.isfinite(v))[0]
        if not len(c): return o
        r=(v[c]-v[i])/(B[i]-B[c]);m=r.min();c=c[r<=m*(1+1e-12)];j=int(c[B[c].argmin()]);o.append((j,max(m,0),B[i]-B[j]));i=j
def plan(d,ok,start=None):
    P=[]
    for h in range(768): P.append(path(d[h],ok if ok.ndim==2 else ok[h]))
    return P
def go(P,e,M,p,T,su):
    """greedy at every 128 tokens; damage priced with e -> (damage over the class's survival, reach, first token of a state step, mean bytes of the state at the end)"""
    B=BY.ravel();cur=np.array([q[0][0] for q in P]);st=96+B[cur].sum();dm=e.reshape(768,-1)[np.arange(768),cur].sum()-0.;ev=sorted((s[1],h,k+1) for h,q in enumerate(P) for k,s in enumerate(q[1:]));pt=0;cut=np.zeros(128,bool);tot=0.;first=None
    order=sorted(range(64),key=lambda u:kc[u])
    n=p
    while n<p+T:
        b=n//128
        while st+S.WIN+b*(S.B4-SV*cut.sum())>M:
            a=~cut;a[64:]&=cut[:64];q=np.where(a,kc/(SV*max(b,1e-9)),np.inf);j=int(q.argmin());y=ev[pt][0] if pt<len(ev) else np.inf
            if q[j]==np.inf and y==np.inf: return tot,n-p,first or T,st
            if y<=q[j]:
                _,h,k=ev[pt];pt+=1;i,l=cur[h],P[h][k][0];st+=B[l]-B[i];dm+=e[h].ravel()[l]-e[h].ravel()[i];cur[h]=l;first=first or n-p
            else: cut[j]=1;dm+=kc[j]
        m=min(128-n%128,p+T-n);tot+=dm*su[n-p:n-p+m].sum();n+=m
    return tot,T,first or T,st
def ok_table(tab): o=np.zeros((5,5),bool); [o.__setitem__((i,KS.index(k)),True) for i,k in enumerate(tab)];return o
X8=ok_table((8,)*5);ALL=np.ones((5,5),bool);CASE=[(c,r) for r in(.5,.6) for c in('N4','N8','N16')]
def ev(okA,cases=CASE):
    out=[]
    for a,b in((0,1),(1,0)):
        P=plan(D[a],okA)
        for c,r in cases:
            T=S.LIM[c];su=S.PR.surv(c,T);p=128;out.append((c,r,*go(P,D[b],S.cap(r,c,p),p,T,su)))
    return out
if __name__=='__main__':
    def show(n,o):
        for c,r in CASE:
            v=np.array([q[2:] for q in o if q[0]==c and q[1]==r],float);print(f'{n:28s} {c:3s} .{int(r*100)} damage {v[0,0]:8.2f} {v[1,0]:8.2f} | reach {v[:,1].mean():6.0f} | first state step {v[:,2].mean():6.0f} | state at the end {v[:,3].mean()/1e6:.2f} MB')
    show('X  K = 8',ev(X8))
    best=None
    for tab in itertools.product((0,2,4,8,16),repeat=5):       # K at 2, 3, 4, 6, 8 bit: more queue at fewer bits only
        if any(tab[i]<tab[i+1] for i in range(4)): continue
        P=plan(D[0],ok_table(tab));s=np.mean([np.log(go(P,D[0],S.cap(r,c,128),128,S.LIM[c],S.PR.surv(c,S.LIM[c]))[0]+1e-9) for c,r in CASE[3:]]);best=min(best or (9e9,0),(s,tab))
    print('best table K at 2 3 4 6 8 bit (.60, text A):',best);show('G  one K a width',ev(ok_table(best[1])));show('H  K a head',ev(ALL))
    show('H without 16',ev(ok_table((8,)*5)|np.array([[k<16 for k in KS]]*5)));show('H, K >= 2',ev(np.array([[k>=2 for k in KS]]*5)))
    P=plan(D[0],ALL)
    for lab,k in(('start',0),('end',-1)): z=np.zeros((5,5),int);[z.__setitem__(np.unravel_index(q[k][0],(5,5)),z[np.unravel_index(q[k][0],(5,5))]+1) for q in P];print(lab,'heads by width (rows 2 3 4 6 8) and K (0 2 4 8 16)\n',z)
