"""score181.py (host, numpy, no GPU): damage in nats of lowering state heads (8 6 4 3 2 bit) and KV heads (4 3 2), decay written out, from replay181.py's parts. Any write constants, no new replay
FROZEN FORECASTS (12-28, before any output of replay181.py on the real model; plan.md Open decisions, consult c140):  A2u better than DB7v | HX1017 better than I7 | G8 better than I7 | G8 against HX1017 left open.  'better' = less predicted damage. A score that misses one of the three does not replace the squared price
  KNOWN BEFORE (files, found while this was written): today's squared price (p164h; both label draws of p103 too) already has A2u below DB7v (32.5 / 69.2) and G8 below I7 (5.3 / 18.1), and so has A2's own objective (123 / 234, 73 / 136). Only HX1017 against I7 (36.5 / 18.1 and 199 / 136, both the wrong way round) can tell the new score from the old ones
STATE HEAD, one text, outputs of piece k, law (a, b, c) = share of old content lost, change of the erase, change of new content A WRITE:
  mean_k   = F_k(a) + b P0_k[D] + c P0_k[E]        F = effect of the loss carried through all writes to come (st_F, saturates); signed
  noise    r_t = e_t - a0 M0 - b0 D - c0 E, (a0 b0 c0) = the law fitted in THIS replay at the replay's constants. The law is taken out of the error before anything is squared, so the mean error is counted once, in mean_k
  damage   = 1/2 sum_k [ E(mean_k^2) + max( E sum_t r_t^2 , E (sum_t r_t)^2 ) ],  E = mean over texts and cuts; the max (coherence of the noise) as the scheduler has it, over the pieces up to the horizon
  labels are drawn, so 1/2 E(effect^2) is the KL in second order. m tokens to come: straight line between the measured horizons, the last piece's rate after the last one
  new constants h' (bh, ch, extra loss x): 1 + a = (1 + a0)(1 + x' ), 1 + b = (1 + b0)(1 + bh') / (1 + bh), same for c (con159b.make's formula turned round); replay ran with x = 0
KV HEAD the same with no law: entries are not rewritten, so no decay, no mean part to carry: rate = 1/2 max(E sum I, E S1^2) / 2048 a token (p179h; p164h for the old code), damage = rate x m
PRICE of one step at n tokens held, m to come = [damage(lower) - damage(now) + conversion] / bytes freed now; KV: rate x m / (4,096 x n // 128)
usage  score181.py retro [--parts GLOB]                 the five arms, new score beside the squared price and A2's own objective sum 1 - exp(a mem); + measured KL on file; intervals over texts
       score181.py price --n N --m M [--served] [--out F]     price of every next step; --served: laws measured at step 178's constants minus A2F's (what a width adds to the arm); else the replay's constants
       score181.py test                                 synthetic heads with a known law against a step-by-step simulation
CONFOUND (log.md 12-26 10:46): accuracy of HX1017 is on file with its own fitted constants (HX1017_u2, arm KB) and with constants put together from the uniform maps (P103, arm KC); I7, G8 only with the latter. HX1017 - I7 is judged on KC against KI (same kind of constants, -7.3 enforced); KB's constants are told beside. A2u and DB7v: fixed 7 MB state, no KV lowering; KV is the same inside each pair"""
import os,sys,glob,argparse,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
A=next((p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.isdir(p+'E-0191/out/coef')),'');O=A+'E-0191/out/f/';CO=A+'E-0191/out/coef/';CALL=os.path.join(HERE,'../../E-0191/calls/coef/')
W=np.array([2,3,4,6,8]);BY=np.where(W==2,7488,2048*W+2624).astype(float);Q=np.arange(768);PAIRS=[(i,j) for i in range(4) for j in range(i,4)]
ARMS=dict(A2u=('n103_A2',CO+'A2_cmp.npz'),DB7v=('n103_DB7',CALL+'DB7_u2_cmp.npz'),I7=('n110_I7',CO+'P110_I7_cmp.npz'),G8=('n110_G8',CO+'P110_G8_cmp.npz'),HX1017=('n103_HX1017',CO+'P103_HX1017_cmp.npz'),HX1017fit=('n103_HX1017',CALL+'HX1017_u2_cmp.npz'))
KL=dict(A2u=15.4,I7=10.2,G8=3.8,HX1017=25.5)      # step 110, measured KL x 1000 a token, 32 fresh texts, constants of the uniform maps (log.md 12-26 09:31, 09:33)
ACC=dict(A2u='85.8 + 2.8 (dev, enforced)',DB7v='85.8',I7='85.3 (KI)',G8='92.4 (K8)',HX1017='92.6 (KC)',HX1017fit='92.0 (KB)')
FORE=(('A2u','DB7v'),('HX1017','I7'),('G8','I7'))
def fit(gr):
    """mkcmp.fit on [.., 10] sums in PAIRS order"""
    G=np.zeros((*gr.shape[:-1],4,4))
    for n,(i,j) in enumerate(PAIRS): G[...,i,j]=G[...,j,i]=gr[...,n]
    X,y=G[...,:3,:3],G[...,:3,3];d=np.sqrt(np.maximum(np.einsum('...ii->...i',X),1e-300));R=np.nan_to_num(X/d[...,None]/d[...,None,:]);ok=np.linalg.eigvalsh(R)[...,0]>1e-6;c=np.zeros(y.shape);c[ok]=np.linalg.solve(R[ok],(y/d)[ok][...,None])[...,0]/d[ok];return c,ok
class Parts:
    def __init__(s,files):
        z=[np.load(f) for f in files];assert z,'no parts of replay181.py';g=lambda k:np.concatenate([x[k] for x in z]).astype(float);assert all(np.array_equal(x[k],z[0][k]) for x in z for k in('s','parts','widths','alf','h_ref')) and z[0]['widths'].tolist()==W.tolist()
        s.end=z[0]['parts'][1:].astype(float);s.k=len(s.end);s.alf=z[0]['alf'];s.h=z[0]['h_ref'].reshape(5,768,3).transpose(1,0,2);P,H,Cn,X,P0,F=(g('st_'+k) for k in('P','H','C','X','P0','F'));s.nt,s.ns=P.shape[:2];r=lambda y:y.reshape(s.nt*s.ns,768,*y.shape[4:]);s.P,s.H,s.C,s.X,s.P0,s.F=map(r,(P,H,Cn,X,P0,F));s.rids=np.concatenate([x['rids'] for x in z]);assert len(set(s.rids.tolist()))==len(s.rids),'a text twice'
        s.law0,s.ok=fit(s.X.sum(0));v=np.concatenate([-s.law0,np.ones((768,5,1))],-1)      # [768, 5, 4]
        s.r1=np.einsum('rhwkx,hwx->rhwk',s.P,v);s.r2=sum((1+(i!=j))*s.H[...,:s.k,n]*(v[...,i]*v[...,j])[None,:,:,None] for n,(i,j) in enumerate(PAIRS));s.law=np.clip(s.law0,[-.5,-1,-1],[.02,.5,.5])
    def laws(s,h,x=0.):
        """constants h [768, 5, 3] (ah = 0, bh, ch) and extra loss x -> the law they give"""
        l=s.law;return np.stack([(1+l[...,0])*(1+x)-1,(1+l[...,1])*(1+h[...,1])/(1+s.h[...,1])-1,(1+l[...,2])*(1+h[...,2])/(1+s.h[...,2])-1],-1)
    def lost(s,a):
        """F_k(a) [rows, 768, k] for one a a head: F / a is read between the grid's points, st_P0 at a >= 0, F stays at its last value past the grid"""
        g=np.concatenate([[0.],-s.alf]);Y=np.concatenate([s.P0[...,:1],s.F/s.alf],-1);t=np.clip(-a,0,g[-1]);i=np.clip(np.searchsorted(g,t,'right')-1,0,len(g)-2);u=(t-g[i])/(g[i+1]-g[i]);y=np.take_along_axis(Y,np.broadcast_to(i[None,:,None,None],(*Y.shape[:-1],1)),-1)[...,0]*(1-u)[:,None]+np.take_along_axis(Y,np.broadcast_to(i[None,:,None,None]+1,(*Y.shape[:-1],1)),-1)[...,0]*u[:,None];return y*np.where(a<0,-t,a)[:,None]
    def mean(s,l): return s.lost(l[:,0])+s.P0[...,1]*l[:,1,None]+s.P0[...,2]*l[:,2,None]      # [rows, 768, k], signed
    def heads(s,l,j,t=slice(None)):
        """[768, k] damage up to the end of each piece: mean part, noise part (law l [768, 3], width index j a head)"""
        c=lambda y:np.cumsum(y,-1);m=c((s.mean(l)[t]**2).mean(0));I=c(s.r2[:,Q,j][t].mean(0));S=c((s.r1[:,Q,j][t]**2).mean(0));return m/2,np.maximum(I,S)/2,I/2,S/2
    def table(s,L):
        """[768, 5, k] damage of every width with the laws L [768, 5, 3]"""
        return np.stack([sum(s.heads(L[:,j],np.full(768,j))[:2]) for j in range(5)],1)
    def at(s,D,m):
        """damage with m tokens to come from [.., k] at the horizons"""
        x=np.concatenate([[0.],s.end]);y=np.concatenate([np.zeros((*D.shape[:-1],1)),D],-1);i=min(int(np.searchsorted(x,m,'left')),len(x)-1) or 1;return y[...,i-1]+(y[...,i]-y[...,i-1])*(m-x[i-1])/(x[i]-x[i-1])
def cmpfile(f): z=np.load(f);assert not np.any(z['ah']);return np.stack([z[k].reshape(768) for k in('ah','bh','ch')],-1).astype(float)
def squared():
    """the price of today: 1/2 max(E I, E S1^2) of the whole error, p164h, nats in 2,048 tokens [768, 5]"""
    z=[np.load(O+f'p164h_s0_{p}.npz') for p in('0-8','8-16','16-24','24-32')];g=lambda k:np.concatenate([x[k] for x in z]);return np.maximum(g('st_I').sum(-1).reshape(-1,768,5).mean(0),(g('st_S1').reshape(-1,768,5)**2).mean(0))/2
def a2loss():
    a=np.stack([np.load(CO+f'U{w}_lin.npz')['a'].ravel() for w in W],1).astype(float);mem=np.load(CO+'RES16.npz')['mem'].ravel();return (lambda a:1-np.exp(np.minimum(a,0)*np.minimum(mem,16384)[:,None])),a
def retro(q):
    s=Parts(sorted(glob.glob(q.parts)));sq=squared();loss,au=a2loss();R=np.random.default_rng(0);T=s.end.astype(int).tolist();tx=np.repeat(np.arange(s.nt),s.ns);bt=[R.integers(s.nt,size=s.nt) for _ in range(1000)];V={};print(f'{s.nt} texts, {s.ns} cuts, horizons {T}; heads x widths without a law fit {int((~s.ok).sum())}; damage in nats a text')
    print('damage at the last horizon: sum over heads = mean part + noise part | heads together, signed sums, first order (mean + noise, mean alone) | squared price, 2,048 tokens | A2 objective without compensation, with the arm\'s law | bytes | KL measured x 1000 | right %')
    for n,(b,f) in ARMS.items():
        w=np.load(A+f'E-0194/b/{b}.jsonl.n103.npz')['bits'].ravel();j=np.searchsorted(W,w);h=np.repeat(cmpfile(f)[:,None],5,1);l=s.laws(h)[Q,j];l=np.clip(l,[-.5,-1,-1],[.02,3,3]);m,o,_,_=s.heads(l,j);M=s.mean(l);r=s.r1[:,Q,j];J=np.cumsum((M+r).sum(1)**2,-1)/2;Jm=np.cumsum(M.sum(1)**2,-1)/2
        ev=(np.cumsum(M**2,-1)/2+np.cumsum(s.r2[:,Q,j],-1)/2).sum(1);V[n]=dict(add=(m+o).sum(0),J=J,ev=ev,sq=sq[Q,j].sum(),a2=loss(au)[Q,j].sum())
        print(f'  {n:9s} {V[n]["add"][-1]:9.3f} = {m.sum(0)[-1]:8.3f} + {o.sum(0)[-1]:8.3f} | {J.mean(0)[-1]:9.3f} {Jm.mean(0)[-1]:9.3f} | {V[n]["sq"]:7.3f} | {V[n]["a2"]:6.1f} {loss(np.repeat(l[:,:1],5,1))[Q,j].sum():6.1f} | {int(BY[j].sum())+96:,} | {KL.get(n,"-")} | {ACC[n]}');print('            by horizon',dict(zip(T,V[n]['add'].round(3).tolist())),flush=True)
    ok=[]
    for a,b in(*FORE,('G8','HX1017'),('HX1017fit','I7')):
        x,y=V[a],V[b];k=lambda u:np.log(u['add'][-1]);g=lambda key:(lambda p,r:(p.mean()-r.mean(),np.percentile([(p-r)[np.isin(tx,t)].mean() if 0 else np.mean([(p-r)[tx==i].mean() for i in t]) for t in bt],(2.5,97.5))))(x[key][:,-1],y[key][:,-1]);d,c=g('ev');e,f=g('J');z=x['add'][-1]<y['add'][-1];fr=(a,b) in FORE;ok+=[z]*fr
        print(f'{a} against {b}: damage ratio {np.exp(k(x)-k(y)):.2f} -> {a if z else b} better {("FORECAST HOLDS" if z else "FORECAST FAILS") if fr else "(open / told)"} | difference a text, squares within texts {d:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}], heads together {e:+.2f} [{f[0]:+.2f}, {f[1]:+.2f}] | squared price ratio {x["sq"]/y["sq"]:.2f} | A2 objective {x["a2"]:.1f} / {y["a2"]:.1f}')
    print('RETRO181:',sum(ok),'of',len(ok),'frozen forecasts hold')
def served():
    """[768, 5, 3] laws measured on the 16 unused texts at step 178's constants, minus A2F's: what each width adds to the arm. 8 bit: the replay's own law (step 178 has no 8-bit cell)"""
    import con177 as C;f=lambda n:C.fit(C.gram(C.E+n))[0].reshape(768,3);t=f('s177lRv');return {w:f(f's178v{w}')-t for w in(6,4,3,2)}
def kvrates():
    """[64 units, (4 > 3, 3 > 2)] nats a token"""
    z=[np.load(f) for f in sorted(glob.glob(O+'p179h_k1_*-*.npz')) if '_0-1.' in f or '_1-6.' in f or '_6-11.' in f or '_11-16.' in f or '_16-21.' in f or '_21-26.' in f or '_26-32.' in f];r=np.concatenate([x['rids'] for x in z]).tolist();assert len(r)==len(set(r))==32,('KV prices: not 32 texts',len(r));g=lambda k:np.concatenate([x[k] for x in z]);U=lambda a:np.moveaxis(a[...,[1,0]],3,2).reshape(len(r)*3,64,2);return np.maximum(U(g('kv_I').sum(-1)).mean(0),(U(g('kv_S1'))**2).mean(0))/2/2048
def price(q):
    s=Parts(sorted(glob.glob(q.parts)));L=s.law.copy()
    if q.served:
        for w,d in served().items(): L[:,W.tolist().index(w)]=d
    D=s.at(s.table(L),q.m);D=D-D[:,4:];D=np.maximum.accumulate(D[:,::-1],1)[:,::-1];cv=s.at(np.cumsum((s.C**2).mean(0),-1)/2,q.m);cv=cv-cv[:,4:];K=kvrates();o=[];b=q.n//128
    for h in range(768):
        for i in(4,3,2,1):
            for j in range(i): o.append(((D[h,j]-D[h,i]+max(0,cv[h,j]))/(BY[i]-BY[j]),0,h,W[i],W[j]))
    for u in range(64):
        for e in(0,1): o.append((K[u,e]*q.m/(4096*b),1,u,4-e,3-e))
    o.sort();print(f'n {q.n} held, m {q.m} to come: nats per MB freed now; cheapest 25 of the first steps (from 8 bit; KV from 4)')
    for p,k,h,i,j in [x for x in o if x[3]==(4 if x[1] else 8)][:25]: print(f'  {p*1e6:10.5f}',f'state layer {h//32} head {h%32}' if not k else f'KV {"KV"[h//32]} layer {h%32//4} head {h%4}',f'{i} > {j}')
    if q.out: np.savez(q.out,D=D,conv=cv,kv=K,n=q.n,m=q.m,laws=L);print('written',q.out)
    S=squared();S=S-S[:,4:];rk=lambda a:a.argsort().argsort();print('order of the heads against the squared price, Spearman by width',{int(W[j]):round(float(np.corrcoef(rk(D[:,j]),rk(S[:,j]))[0,1]),3) for j in range(4)},'| damage, sum over heads, new / squared at 2,048',{int(W[j]):(round(float(D[:,j].sum()),2),round(float(S[:,j].sum()),2)) for j in range(4)})
def test(q):
    """768 heads with a state of 3 numbers that decay at 3 speeds, 5 widths, 6 rows: x' = g x + u, D = (g - 1) x, read = q x, N_k = sum over the piece of d_p (read). Truth = the recursion run with ANOTHER law and the same noise; parts are made the way replay181.py makes them"""
    import tempfile;R=np.random.default_rng(0);n,T,pb=6,256,[0,64,256];g=1-10**R.uniform(-3,-.7,(768,1,3));l0=np.stack([-10**R.uniform(-5,-2.3,(768,5)),R.normal(0,.05,(768,5)),R.normal(0,.05,(768,5))],-1);x0=R.normal(0,3,(n,768,1,3));u=R.normal(.1,.3,(T,n,768,1,3));d=R.normal(.05,1,(T,n,768,1,3))*.05;eps=R.normal(0,.05,(T,n,768,5,3));alf=-np.array([1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1]);pt=lambda t:0 if t<64 else 1
    def go(l,ep):      # effect on every piece of the path with law l [768, m, 3] and noise ep -> [n, 768, m, k]
        S=x0;M=np.repeat(S,l.shape[1],2);o=np.zeros((n,768,l.shape[1],2));a,b,c=(l[...,i,None] for i in range(3))
        for t in range(T): A_=g*M;o[...,pt(t)]+=((A_-g*S)*d[t]).sum(-1);M,S=A_+u[t]+a*M+b*(A_-M)+c*u[t]+(ep[t] if ep is not None else 0),g*S+u[t]
        return o
    Lw=np.zeros((T+1,2,n,768,1,3))
    for t in range(T-1,-1,-1): Lw[t]=g*Lw[t+1];Lw[t,pt(t)]+=g*d[t]
    P=np.zeros((n,768,5,2,4));H=np.zeros((n,768,5,3,10));X=np.zeros((n,768,5,10));P0=np.zeros((n,768,2,3));S=x0;M=np.repeat(S,5,2);t2=0
    for t in range(T):
        E=np.broadcast_to(u[t],M.shape);D=(g-1)*M;e=l0[...,0,None]*M+l0[...,1,None]*D+l0[...,2,None]*E+eps[t];Y=np.stack([M,D,E,e],-1);z=np.einsum('knhwc,nhwci->nhwki',np.broadcast_to(Lw[t+1],(2,*M.shape)),Y);P+=z;P0+=np.einsum('knhwc,nhwci->nhki',Lw[t+1],np.stack([S,(g-1)*S,u[t]],-1));t2=t2+np.einsum('knhwc,nhwc->nhwk',np.broadcast_to(Lw[t+1],(2,*M.shape)),eps[t])**2
        for i,(a,b) in enumerate(PAIRS): H[...,:2,i]+=z[...,a]*z[...,b];X[...,i]+=(Y[...,a]*Y[...,b]).sum(-1)
        M=M+D+E+e;S=g*S+u[t]
    zz=np.zeros((768,7));F=go(np.stack([np.broadcast_to(alf,(768,7)),zz,zz],-1),None).transpose(0,1,3,2);sh=lambda y:y.reshape(n,1,24,32,*y.shape[2:]);f=os.path.join(tempfile.mkdtemp(),'t.npz');np.savez(f,st_P=sh(P),st_H=sh(H),st_C=np.zeros((n,1,24,32,5,2)),st_X=sh(X),st_P0=sh(P0),st_F=sh(F),s=[0],parts=pb,widths=W,alf=alf,h_ref=np.zeros((5,24,32,3)),rids=list(map(str,range(n))))
    s=Parts([f]);rel=lambda a,b:float(np.sqrt(((a-b)**2).sum()/(b**2).sum()));e1=rel(P[...,3],go(l0,eps));print('sum of the parts = the closed loop as run:',f'{e1:.1e}');assert e1<1e-9;print('law found again, rms error a b c',np.sqrt(((s.law-l0)**2).mean((0,1))).round(5).tolist())
    hb=np.zeros((768,5,3));hb[...,1:]=R.normal(0,.05,(768,5,2));x=-10**R.uniform(-4,-2,(768,1));new=lambda l:np.stack([(1+l[...,0])*(1+x)-1,(1+l[...,1])*(1+hb[...,1])-1,(1+l[...,2])*(1+hb[...,2])-1],-1);l1=new(l0);assert np.allclose(s.laws(hb,x),new(s.law));L=s.laws(hb,x);me=lambda l:np.stack([s.mean(l[:,j]) for j in range(5)],2);tm=go(l1,None);tr=go(l1,eps);e=[rel(me(l1),tm),rel(me(L),tm),rel(me(L)+s.r1,tr)];li=(s.P0[:,:,None]*l1[:,:,None][None]).sum(-1)
    print(f'OTHER constants, no new replay, relative rms error against the recursion run again: mean part with the true law {e[0]:.3f}, with the law fitted here {e[1]:.3f}, mean + noise {e[2]:.3f}; a straight line in a (true law): {rel(li,tm):.3f}');r=rel(s.r2,t2);print(f'squares of the noise alone: {r:.3f} relative rms from the true ones; whole error / noise {H[...,:2,9].sum()/t2.sum():.2f}')
    D=s.table(L);assert np.allclose(s.at(D,64.),D[...,0]) and np.allclose(s.at(D,256.),D[...,1]) and np.allclose(s.at(D,448.),2*D[...,1]-D[...,0]) and np.allclose(s.at(D,32.),D[...,0]/2);print('at',s.at(D,64.).sum().round(3),'horizons PASS');assert e[0]<.1 and e[2]<.1 and r<.1;print('SCORE181 TEST PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('retro','price','test'));p.add_argument('--parts',default=O+'p181_long_*.npz');p.add_argument('--n',type=int,default=5120);p.add_argument('--m',type=float,default=2048);p.add_argument('--served',action='store_true');p.add_argument('--out');q=p.parse_args();globals()[q.mode](q)
