"""path178d.py = path178.py, FREE only, with measured delay curves k(d) (refit164.npz K_mem: slow state heads grow, KV 4 > 3 fades): schedule chosen with k = 1 (FLAT) or with k(d) (TIME), both priced with k(d). A state step is given the head's class curve (transfer to 8 > 6, 6 > 4 .. is assumed).
path178.py (host, numpy, no GPU, no accuracy): what does a FREE state floor buy? Same caps, price R (half max(I, S) a token), k = 1 at every delay, survival S as in solve164r.
A2    today's method: a head goes 8 bit -> its A2 width in one step
FREE  a head goes down step by step on the lower convex hull of (bytes, damage) over 8 6 4 3 2 bit; next step = least damage-to-go a byte freed now, against the KV cuts in the same queue; no last width is set
SL_*  the same state steps, but only when all KV is at 2 bit
Widths and order are chosen on 16 texts and PRICED ON THE OTHER 16 (both ways, mean). Lower caps: today's cap minus x MB (A2 cannot fit there). FORECAST only: the write law at 3 and 6 bit is off by .048 / .033 (step 177), and this price did not order width plans by accuracy (step 99, 171)"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import numpy as np,price164 as P4,solve164 as S4
F,PR=P4.F,P4.PR;z=[np.load(F.D+f'E-0191/out/f/p164h_s0_{p}.npz') for p in P4.PARTS];g=lambda k:np.concatenate([x[k] for x in z])
I=g('st_I').sum(-1).reshape(32,3,768,5)/2;S1=g('st_S1').reshape(32,3,768,5)**2/2
if '--keys' in sys.argv: print({k:z[0][k].shape for k in z[0].files});sys.exit()
KU=lambda a:np.moveaxis(a[...,[1,0]],3,2).reshape(32,3,64,2);kI,kS=KU(g('kv_I').sum(-1)),KU(g('kv_S1'));W=[2,3,4,6,8];w2=np.array(F.units()['width'])
import refit164 as RF;PM=RF.load()
ref=dict(np.load(os.path.join(HERE,'priceR164.npz')))
def half(t):
    st=np.maximum(I[t].mean((0,1)),S1[t].mean((0,1)))/2048;st-=st[:,4:];st=np.maximum(np.maximum.accumulate(st[:,::-1],1)[:,::-1],0)
    a=kI[t]/2;b=kS[t]**2/2;return st,np.maximum(a.mean((0,1)),b.mean((0,1)))/2048
def hull(c):      # steps (from, to) with rising damage a byte
    B=[F.cost(v) for v in W];o=[];i=4
    while i>0: r=[(c[j]-c[i])/(B[i]-B[j]) for j in range(i)];j=int(np.argmin(r));o.append((i,j));i=j
    return o
def run(k,p,cut,st,kv,ev,mode):
    H=S4.LIM[k];M=int(S4.cap(p,H))-cut;n=np.array([p]+F.grid(p,p+H));m=np.array([F.blk(int(x)) for x in n]);need=F.UB+F.WIN+m*S4.B4-M;SV=PR.surv(k,H);Q=RF.Price(PM,p,SV,'mem');GT=np.array([Q.G(int(x)) for x in n]);G1=np.array([SV[x-p+1:].sum() for x in n]);bd=2+PM['band'];tm=mode=='TIME';a2=np.array([W.index(int(x)) for x in w2]);stf,kvf=ev
    B=np.array([F.cost(v) for v in W],float);sv=np.concatenate([S4.D3,S4.D2]);cut_=np.zeros(128,bool);cur=np.full(768,4);H_=[[(4,a2[i])] if a2[i]<4 else [] for i in range(768)] if mode[-2:]=='A2' else [hull(st[i]) for i in range(768)];ptr=np.zeros(768,int)
    def nx(i): return H_[i][ptr[i]] if ptr[i]<len(H_[i]) else None
    r=np.full(768,np.inf);f=np.zeros(768)
    kq=[0]
    def upd(i):
        s=nx(i)
        if s is None: r[i]=np.inf
        else: f[i]=B[s[0]]-B[s[1]];r[i]=(st[i,s[1]]-st[i,s[0]])/f[i]*(GT[kq[0],bd[i]] if tm else G1[kq[0]])
    for i in range(768): upd(i)
    D=kv.T.ravel();De=kvf.T.ravel();tot=[0.,0.];fr=0.;fs=0.;tok=[]
    for q in range(len(n)):
        kq[0]=q
        if need[q]>0:
            for i in range(768): upd(i)
        fr=fs+m[q]*(sv*cut_).sum()
        while fr<need[q]-1e-6:
            av=~cut_;av[64:]&=cut_[:64];x=np.where(av&(m[q]>0),D*(np.repeat(GT[q,:2],64) if tm else G1[q])/(sv*max(m[q],1)),np.inf);j=int(x.argmin());i=int(r.argmin());sok=mode[:2]!='SL' or cut_.all()
            if x[j]==np.inf and (r[i]==np.inf or not sok): return None,int(n[q])
            if sok and r[i]<=x[j]: a,b=nx(i);tot[0]+=(stf[i,b]-stf[i,a])*GT[q,bd[i]];fs+=f[i];fr+=f[i];cur[i]=b;ptr[i]+=1;upd(i);tok.append((n[q],f[i]))
            else: cut_[j]=1;tot[1]+=De[j]*GT[q,j//64];fr+=sv[j]*m[q]
    y=np.array(tok) if tok else np.zeros((1,2));c=np.cumsum(y[:,1]);md=y[min(np.searchsorted(c,c[-1]/2),len(y)-1),0];code=np.mean([W[x] for x in cur]);return (tot[0],tot[1],np.bincount(cur,minlength=5).tolist(),code,int(md)),None
R=np.random.default_rng(0).permutation(32);hs=[half(R[:16]),half(R[16:])];full=half(np.arange(32));print('check against priceR164: state at A2',float(full[0][np.arange(768),[W.index(int(x)) for x in w2]].sum()),float(ref['a_st'].sum()),'KV',full[1].sum(0),ref['a_kv'].sum(0))
for k in('N4','N8','N16'):
    for cut in(0,1000000):
        for mode in('FLAT','TIME'):
            o=[run(k,60,cut,*hs[a],hs[1-a],mode) for a in(0,1)];x=[v for v,_ in o]
            print(k,f'cap -{cut/1e6:.1f} MB {mode:8}',('nats a text %.2f = state %.2f + KV %.2f | heads at 2 3 4 6 8 %s, mean code width %.2f, half of the state bytes gone at token %d'%(*(np.mean([v[0]+v[1] for v in x]),np.mean([v[0] for v in x]),np.mean([v[1] for v in x])),x[0][2],np.mean([v[3] for v in x]),x[0][4])) if x[0] and x[1] else f'does not fit from token {o[0][1] or o[1][1]}',flush=True)
