"""plan207.py (host, numpy; step 207, arm V): a state head goes down a path over (bits, K), K = length of its FP8 queue in {0, 2, 4, 8}. Path = sched204.py's: price(w, K) = price(w) at K = 8 (against the exact state, monotone in the width) x read error(w, K) / read error(w, 8) of queue204.py, the two recorded texts POOLED; greedy hull on damage a freed byte from the cheapest start. KV heads, caps, survival, times: sched179.py's, unchanged
Bytes of a head: S.K9.c(w) + 264 (K - 8)
  plan207.py ratio A.npz B.npz   -> rat207.npz beside this file (pooled read-error ratios [768, 5 widths, 4 K], with the sums they come from)
  plan207.py                     -> checks, the paths, reach and state bits of V beside X at .50 and .60
solve(M, p, T, ...) -> events, last token held; table(E) -> [[n, {'v': [[w, K, [heads]]], 'l': [[role, layer, head, w]]}]], start(P) -> [768] K at 8 bit"""
import os,sys,hashlib,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);import sched179 as S
KS=(0,2,4,8);W=S.W;F=os.path.join(HERE,'rat207.npz');BY=np.array([[S.K9.c(w)+264*(K-8) for K in KS] for w in W],float);BF=BY.ravel();OPT=[(w,K) for w in W for K in KS]
def ratio(a,b):
    R=[np.load(f) for f in(a,b)];s=np.stack([[[r[f'{w}|{K}|rabs'] for K in KS] for w in W] for r in R]).astype(float);s=np.moveaxis(s,3,1)      # [text, 768, width, K]
    assert s.shape==(2,768,5,4) and np.isfinite(s).all() and (s[...,3]>0).all();t=s.sum(0);np.savez_compressed(F,rat=t/t[:,:,3:],rabs=s,W=W,K=KS,src=[hashlib.sha256(open(f,'rb').read()).hexdigest()[:16] for f in(a,b)]);print(F,os.path.getsize(F),'B')
def price(only8=False):
    """-> D [768, 5, 4] damage a token of every option, KV [64, 2], source of the KV prices"""
    x,src=S.load(S.O+'p179h_k1');t=np.arange(32);f=lambda a,b:np.maximum(x[a][t].mean((0,1)),x[b][t].mean((0,1)))/2048
    raw=np.maximum.accumulate(f('sI','sS')[:,::-1],1)[:,::-1];z=np.load(F);assert z['W'].tolist()==W and tuple(z['K'])==KS;D=raw[:,:,None]*z['rat'].clip(0,1e3)      # 1e3: sched204.py's bound, against a head that ran away
    if only8: D=D.copy();D[:,:,:3]=np.inf
    return D,S.prices(x,t)[1],src
def path(d):
    """one head: start = least damage among the 8-bit options (ties: least bytes; the engine writes every prompt state at 8 bit. Three heads, 20 21 43, have a flat price and would start lower by .1 to 14 % of nearly nothing: their first step costs nothing and comes first); then the least damage a freed byte (ties: least bytes); a width never rises again (the free hull does it in 18 heads, as 2 bit K 8 > 3 bit K 2: codes made wider bring nothing back, and its price is that of a head that was never at 2 bit) -> [(option, slope, bytes freed)]"""
    v=d.ravel();i=16+int(np.lexsort((BF[16:],v[16:]))[0]);o=[(i,0.,0.)]
    while 1:
        c=np.where((BF<BF[i])&np.isfinite(v)&(np.arange(20)<4*(i//4+1)))[0]
        if not len(c): return o
        r=(v[c]-v[i])/(BF[i]-BF[c]);m=r.min();c=c[r<=m+1e-12*abs(m)];j=int(c[BF[c].argmin()]);o.append((j,m,BF[i]-BF[j]));i=j
def paths(D): return [path(d) for d in D]
def start(P): assert {OPT[q[0][0]][0] for q in P}=={8},'a head starts below 8 bit';return [OPT[q[0][0]][1] for q in P]
def solve(M,p,T,P,kv):
    q=np.zeros(768,int);r=np.array([o[1][1] if len(o)>1 else np.inf for o in P]);D=kv.T.ravel();cut=np.zeros(128,bool);st=96+sum(BF[o[0][0]] for o in P);E=[]
    for n in S.grid(p,p+T):
        b=n//128
        while st+S.WIN+b*(S.B4-(S.SV*cut).sum())>M:      # as sched179.solve, arm Q
            a=~cut;a[64:]&=cut[:64];x=np.where(a,D/(S.SV*b),np.inf) if b else np.full(128,np.inf);j=int(x.argmin());i=int(r.argmin())
            if x[j]==np.inf and r[i]==np.inf: return [e for e in E if e[0]<n],n-1
            if r[i]<=x[j]: q[i]+=1;o=P[i];E.append((n,'v',i,OPT[o[q[i]][0]]));st-=o[q[i]][2];r[i]=o[q[i]+1][1] if q[i]+1<len(o) else np.inf
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T
def table(E):
    T={};o=[]
    for n,k,i,w in E: T.setdefault(n,dict(v={},k={}))[k][i]=w      # several steps of one head at one token: the last one, coded once
    for n,e in T.items():
        x={}
        if e['v']: x['v']=[[w,K,sorted(i for i,z in e['v'].items() if z==(w,K))] for w,K in sorted(set(e['v'].values()),reverse=True)]
        if e['k']: x['l']=[['KV'[u//32],u%32//4,u%4,int(w)] for u,w in sorted(e['k'].items())]
        o.append([n,x])
    return o
def main():
    D,kv,src=price();P=paths(D);X8=paths(price(True)[0]);k0=np.array(start(P));print('KV prices',src);print('start: all at 8 bit; heads by K',{K:int((k0==K).sum()) for K in KS});print('start of X in the same words',set(start(X8)))
    for t,Q in(('last option of V',P),('last option of X',X8)): z=np.zeros((5,4),int);[z.__setitem__(np.unravel_index(q[-1][0],(5,4)),z[np.unravel_index(q[-1][0],(5,4))]+1) for q in Q];print(t,'(rows 2 3 4 6 8 bit, columns K',KS,')\n',z)
    v={};up=dn=both=0
    for q in P:
        for a,b in zip(q,q[1:]): (w,K),(u,L)=OPT[a[0]],OPT[b[0]];v[(w,K,u,L)]=v.get((w,K,u,L),0)+1;up+=L>K;dn+=L<K;both+=L!=K and w!=u
    print('steps on the paths',sum(v.values()),'; K rises',up,', falls',dn,', K and bits together',both,', bits only',sum(n for z,n in v.items() if z[1]==z[3]));print('options visited:',{OPT[i]:n for i,n in sorted({i:sum(i==s[0] for q in P for s in q) for i in range(20)}.items(),reverse=True) if n});print('most used steps',sorted(v.items(),key=lambda z:-z[1])[:12])
    # X in these words = sched179's own solve of arm X
    x,_=S.load(S.O+'p179h_k1');st,_=S.prices(x,np.arange(32));m=S.menu(os.path.join(HERE,'cells_all.npz'),[]);n=0
    for k in('N4',):
        for r in(.5,.6):
            for p in(37,300):
                M=S.cap(r,k,p);T=S.LIM[k];a,e=S.solve('Q',M,p,T,st,kv,m,0);b,g=solve(M,p,T,X8,kv);f=lambda E:sorted((z[0],z[1]!='k',z[2],z[3][0] if isinstance(z[3],tuple) else z[3]) for z in E);assert e==g;n+=f(a)==f(b);print('X by sched179.solve = X here:',f(a)==f(b),len(a),len(b),'steps, reach',e-p)
    for r in(.5,.6):
        for k in S.LIM:
            T=S.LIM[k];o=[]
            for p,wt in S.prompts(k):
                M=S.cap(r,k,p)
                for a,Q in((0,X8),(1,P)):
                    E,e=solve(M,p,T,Q,kv);w=np.full(768,8);K=np.array(start(Q));L=0.;A=np.zeros(3);t0=p;c=lambda:np.array([w.mean(),K.mean(),(96+BF[[OPT.index((int(i),int(j))) for i,j in zip(w,K)]].sum())*8/768/16384]);now=c();ev={}
                    for z in E:
                        if z[1]=='v': ev.setdefault(z[0],[]).append(z)
                    first=min(ev) if ev else e
                    for nn,L in ev.items():
                        A+=now*(nn-t0);t0=nn
                        for z in L: w[z[2]],K[z[2]]=z[3]
                        now=c()
                    A+=now*(e-t0);o.append((a,wt,e-p,*(A/(e-p)),*now,first-p))
            o=np.array(o)
            for a in(0,1): v=o[o[:,0]==a];v=(v*(v[:,1:2]/v[:,1].sum())).sum(0);print(f'r {r:.2f} {k:3s} {"XV"[a]}: tokens held {v[2]:6.0f} of {T} | mean over the text: code bits {v[3]:.2f}, K {v[4]:.2f}, all bytes {v[5]:.2f} bit | at its last token {v[6]:.2f}, {v[7]:.2f}, {v[8]:.2f} | first state step {v[9]:.0f}',flush=True)
if __name__=='__main__': ratio(*sys.argv[2:4]) if sys.argv[1:2]==['ratio'] else main()
