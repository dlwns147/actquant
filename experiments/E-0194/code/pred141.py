"""pred141.py: step 141, predictions from the retention a_h alone (grp141.py), no fitted number; written before any output of the kill test. -> E-0194/pred141b.npz (never written over; pred141.npz = the first version, shares of SL and FA only)
share of the static damage at n = tokens after s: independent errors 1 - a^(2n), aligned errors (1 - a^n)^2, averaged over the n of a window, then over heads with weights V_h:
  price  Eq. 8 price of the head at its width (E-0128 calib152.npz; for 8 -> 3 bit: price(3) - price(8)). V_h of the plan, in the unit of KL: THE prediction P2 is read on (independent form)
  read   static error of the stored matrix: residual of one write at that width beyond the mean law (E-0194/law/U{w}u gram) / (1 - a^2); for step 104's read errors
  equal  every head the same
DAMAGE itself (change of 02:50): KL a token of head h at n = V_h (1 - a^(2n)) + C_h a^(2n), nats, summed over heads; V_h = noise_h^2 / (1 - a^2) x sensitivity. Both factors are on file as one product: price103's I = <L, e>^2 (L = adjoint of the summed log p of drawn labels,
  e = error of one closed-loop write at that width; 32 texts of step 104, 2 draws, horizon 2,048): KL = I / 2 (Fisher), so V_h = I_writes / 2 / sum_n (1 - a^(2n)), C_h = I_conversion / 2 / sum_n a^(2n). The gradient is of the exact run; not a fitted number, but step 103c found this price 5 to 7 times too low for some heads
Retrodiction of step 103c (exact -> all 4 bit with 58 heads at 6: U4S the protected, U4R the controls) with the damage.
Retrodiction of step 104 (r104_{0,1}, exact state to s, then HX1017): layer bands of 'loc' (own read error; layers of a band weighted by the measured static error of the layer, arm P) and pooled KL (price)"""
import numpy as np,torch,glob,os,sys
import grp141 as G
R=G.R;W=((0,64),(64,256),(256,1024),(1024,2048));X=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..');a=G.keep();S,F=G.groups(a);PR=G.prot();N=G.np_(PR);z=np.load(X+'/E-0128/results/p52/calib152.npz');ix={int(w):i for i,w in enumerate(z['widths'])};price=lambda w:z['cost'][:,ix[w]].astype(float).reshape(24,32)
def resid(w):
    g=G.gram(f'U{w}');A,y,e=g[...,:3,:3],g[...,:3,3],g[...,3,3];s=np.sqrt(np.maximum(np.diagonal(A,axis1=-2,axis2=-1),1e-300));B=A/s[...,None]/s[...,None,:];v=y/s;c=np.stack([np.linalg.lstsq(p,q,rcond=1e-10)[0] for p,q in zip(B.reshape(-1,3,3),v.reshape(-1,3))]).reshape(v.shape);return np.maximum(e-(c*v).sum(-1),0)
f={}
for n in('independent','aligned'): f[n]=np.stack([(lambda p:1-p**2 if n[0]=='i' else (1-p)**2)(a[...,None]**np.arange(u,v)).mean(-1) for u,v in W],-1)      # [layer, head, window]
sh=lambda n,w,m=None:(lambda w:(f[n]*w[...,None]).sum((0,1))/w.sum())(w*(1 if m is None else m))
q=lambda x:'  '.join(f'{v:5.3f}' for v in x);mem=1/(1-a);o={}
print('a_h: 8-bit record; memory 1 / (1 - a), percentiles 5 33 50 67 95',np.percentile(mem,(5,33,50,67,95)).round(1).tolist(),'| HX1017 record, correlation of logs %.3f'%np.corrcoef(np.log(mem).ravel(),np.log(np.load(R+'E-0191/out/coef/RES16.npz')['mem']).ravel())[0,1])
if '--groups' in sys.argv or 1:
    V={'price':price(3)-price(8),'read':resid(3)/(1-a*a),'equal':np.ones((24,32))};print('\nKILL TEST, 8 -> 3 bit: predicted share of the static damage in the windows',W)
    for g,m in(('slow',S),('fast',F)):
        print(f'{g}: 256 heads, median memory {np.median(mem[m]):.1f} [{mem[m].min():.1f}, {mem[m].max():.1f}], share of all price {(V["price"]*m).sum()/V["price"].sum():.3f}, of all static matrix error {(V["read"]*m).sum()/V["read"].sum():.3f}')
        for w in V:
            for n in f: o[f'{g}_{w}_{n}']=sh(n,V[w],m);print(f'  {w:5s} {n:11s} {q(o[f"{g}_{w}_{n}"])}'+('   <- P2' if (w,n)==('price','independent') else ''))
def dmg():
    Q=[np.load(x) for x in sorted(glob.glob(R+'E-0191/out/f/p103_KIVI_s[01]_*-*.npz')) if 'own' not in x];assert len(Q)==8 and all(x['widths'].tolist()==[2,3,4,6,8] for x in Q);I=np.concatenate([x['st_I'] for x in Q]);assert I.shape[0]==64;I=np.nanmean(I,(0,1))/2;k=a[...,None]**(2*np.arange(2048));return I[...,1]/(1-k).sum(-1)[...,None],I[...,0]/k.sum(-1)[...,None]
Vd,Cd=dmg();ki=lambda b_:np.searchsorted((2,3,4,6,8),b_)
def D(b_,m=None):
    """plan of widths b_, heads m -> KL a token by window"""
    t=lambda X_:np.take_along_axis(X_,ki(b_)[...,None],2);x=t(Vd)*f['independent']+t(Cd)*(1-f['independent']);return (x*(1 if m is None else m[...,None])).sum((0,1))
b3=np.full((24,32),3);r5=lambda x:'  '.join(f'{1000*v:7.2f}' for v in x);print('\nDAMAGE, 8 -> 3 bit, KL x 1,000 a token: late (from s), then the static arm = V summed; NP = heads outside the 58')
for g,m in(('SL',S),('FA',F),('NP',N),('the 58',PR)):
    y=D(b3,m);st=(Vd[...,1]*m).sum();o['dam_'+g]=y;o['stat_'+g]=st;print(f'  {g:7s} {int(m.sum())} heads, of the 58 {int((m&PR).sum())}, median memory {np.median(mem[m]):6.1f} | late {r5(y)} | static {1000*st:.2f} | share {q(y/st)} | mean 0-2,048: {1000*(y*[64,192,768,1024]).sum()/2048:.2f}')
for w in('price','read'): o['np_'+w]=sh('independent',V[w],N);print(f'  NP share by {w}: {q(o["np_"+w])}; NP has {(V[w]*N).sum()/V[w].sum():.3f} of all {w}')
L=[len([0 for x in S[l]*(np.argsort(np.argsort(a.ravel())).reshape(24,32)[l]>=512) if x]) for l in range(24)];print('slow group: heads that are also in the slowest third of all 768:',sum(L))
P=torch.load(R+'E-0183/plans/HX1017.pt',map_location='cpu',weights_only=False)['plan'];b=np.stack([np.asarray(P[k][0]) for k in sorted(P)]).astype(int);pick=lambda f_:sum(np.where(b==w,f_(w),0) for w in(2,3,4,6,8));U={'price':pick(price),'read':pick(resid)/(1-a*a),'equal':np.ones((24,32))}
Z=[np.load(x) for x in sorted(glob.glob(R+'E-0194/b/r104_[01].jsonl.r104.npz'))];ar=Z[0]['arms'].tolist();sw=[int(x) for x in Z[0]['s']];ip=ar.index('P');K=[k for k,x in enumerate(ar) if x[0]=='W'];kl=np.concatenate([x['kl'] for x in Z]).astype(float);loc=np.concatenate([x['loc'] for x in Z]).astype(float);A=lambda x,k,s,u,v:np.nanmean(x[:,k,s+u:s+v],(0,1))
num,den=(np.stack([sum(A(loc,k if t else ip,sw[k],u,v) for k in K) for u,v in W]) for t in(1,0));kn,kd=(np.array([sum(A(kl,k if t else ip,sw[k],u,v) for k in K) for u,v in W]) for t in(1,0))
print('\nRETRODICTION OF STEP 104, exact -> HX1017 (E-0194 b/r104), windows',W);err={}
for u,v in((0,8),(8,16),(16,24)):
    me=num[:,u:v].sum(1)/den[:,u:v].sum(1);print(f'layers {u}-{v-1}: read error, measured  {q(me)}')
    for w in U:
        for n in f: s=np.stack([(f[n][l]*U[w][l][:,None]).sum(0)/U[w][l].sum() for l in range(u,v)],1);y=(s*den[:,u:v]).sum(1)/den[:,u:v].sum(1);o[f'r104_{u}_{w}_{n}']=y;err.setdefault((w,n),[]).append(np.abs(y-me));print(f'  {w:5s} {n:11s} {q(y)}   largest miss {np.abs(y-me).max():.3f}')
me=kn/kd;print(f'KL, all layers, measured  {q(me)}')
for w in U:
    for n in f: y=sh(n,U[w]);o[f'r104_kl_{w}_{n}']=y;print(f'  {w:5s} {n:11s} {q(y)}   largest miss {np.abs(y-me).max():.3f}'+('   <- form of P2' if (w,n)==('price','independent') else ''))
print('mean miss over the 12 band values:',{f'{w} {n}':round(float(np.mean(x)),3) for (w,n),x in err.items()});
print('\nRETRODICTION OF STEP 103c, KL x 1,000, exact -> 4 bit, 58 heads at 6; s 2,048, 4,096, 6,144 pooled');y={}
for n,t in(('U4S','protected'),('U4R','controls')):
    x=np.load(R+f'E-0194/b/n103_{n}.jsonl.n103.npz');me=np.nanmean(x['dam'][:,0,:,1:],(0,1));at=np.nanmean(x['dam'][:,0,1,1:],0);y[n]=(me,D(x['bits']));o['c103_'+n]=y[n][1];e=price(4)*(x['bits']==4)+price(6)*(x['bits']==6);print(f'  {n} {t:9s} measured {r5(me)} | s 4,096 {r5(at)} | damage {r5(y[n][1])} | Eq. 8 x share, U4S 0-64 set to its measured value {r5(sh("independent",e)*e.sum()*(y["U4S"][0][0]/(lambda q_:(sh("independent",q_)*q_.sum())[0])(price(4)*(np.load(R+"E-0194/b/n103_U4S.jsonl.n103.npz")["bits"]==4)+price(6)*(np.load(R+"E-0194/b/n103_U4S.jsonl.n103.npz")["bits"]==6))))}')
i=[y['U4R'][k]/y['U4S'][k] for k in(0,1)];print('  controls / protected: measured',q(i[0]),'| damage',q(i[1]));hx=D(b);sthx=sum((Vd[...,i_]*(b==w)).sum() for i_,w in enumerate((2,3,4,6,8)));o['r104_dam']=hx;print('step 104 by the damage, KL x 1,000: late',r5(hx),'measured',r5(kn/3),'| static',round(1000*sthx,2),'measured',r5(kd/3),'| share',q(hx/sthx));p=R+'E-0194/pred141b.npz'
if os.path.exists(p): old=np.load(p);assert all(np.allclose(old[k],o[k]) for k in o),'another prediction is on file';print('same as',p)
else: np.savez(p,a=a,slow=S,fast=F,NP=N,prot=PR,windows=W,**o);print('written',p)
