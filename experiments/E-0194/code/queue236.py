"""queue236.py (host): p116: do the new prices change the STATE / KV exchange? Both queues at the same cap: bytes freed from state and from KV at each token, largest gap while KV is still mixed; and how many state heads differ then"""
import numpy as np,sched179 as S
x,_=S.load(S.O+'p179h_k1');xs,xk=map(np.asarray,S.prices(x,np.arange(32)));Z=np.load('../fit236.npz');f=lambda a:np.c_[a[:,::-1],np.zeros(768)];dk=lambda a:np.diff(np.c_[np.zeros(64),a],axis=1);Q=dict(X=(xs,xk),H=(f(Z['state']),dk(Z['kv'])),L=(f(Z['lstate']),dk(Z['lkv'])));ok=np.ones((768,5),bool);p=40;W=S.W
for k,r in(('N4',.5),('N8',.5),('N16',.5),('N4',.6),('N8',.6),('N16',.6)):
    T=S.LIM[k];o={}
    for a in Q:
        E,e=S.solve('Q',S.cap(r,k,p),p,T,*Q[a],ok,0);s=np.full(768,8);v=np.full(64,4);tr={}
        for n,q,i,w in E: (s if q=='s' else v)[i]=w;tr[n]=(s.copy(),v.copy())
        o[a]=(tr,e-p,E[0][0]-p)
    def at(a,n):
        t=[m for m in o[a][0] if m<=n];return o[a][0][t[-1]] if t else (np.full(768,8),np.full(64,4))
    g=range(o['X'][2]//128*128+p//128*128+128,T,128);by=lambda s:S.B[np.searchsorted(W,s)].sum()
    for a in 'HL':
        d=[(abs(by(at('X',n)[0])-by(at(a,n)[0])),n) for n in g];m,n=max(d);X,Y=at('X',n),at(a,n);print(k,r,a,'reach',o['X'][1],o[a][1],'first cut',o['X'][2],o[a][2],f'| largest gap in state bytes {m/1e6:.2f} MB at token {n-p}: state MB X {by(X[0])/1e6:.2f} {a} {by(Y[0])/1e6:.2f}, KV bits X {X[1].mean():.2f} {a} {Y[1].mean():.2f}, heads differing {int((X[0]!=Y[0]).sum())} | mean over tokens: heads differing {np.mean([(at("X",n)[0]!=at(a,n)[0]).sum() for n in g]):.0f}')
