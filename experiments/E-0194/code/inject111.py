"""inject111.py (step 111): the price's own error trajectories put into the exact run of price103.py (fp32 model, FP32 state, KV 3 bit) at a factor f, for the plans HX1017, I7, H7; KL(exact || injected) per output position s .. s + HOR - 1, s = 2,048.
Error of a head = price_state's: conversion at s, then every write with its queue error, closed loop on the EXACT run's k, v, g, b, compensation of the uniform maps. In the injected window every layer makes it again from the stored exact inputs, for all 5 widths as price_state does (one coding for all plans and f),
  while the damaged states, one per row, are scanned beside it on their own damaged inputs: D <- exact write(D) + f e_t. Rows of ONE batch per text: f = 0 (the reference of the KL), then plan-subset x f.
KV offsets (stored - exact) are those of the exact run in the main rows, as in the price; `live` rows (f = 1) round the damaged run's own K and V again, as the engine does.
Prices of the same texts: price103's window with gradient, DRAWS label draws (draw 0 = its seed 0).
OUT.npz: kl [text, subset, f, position], kl_live [text, subset, position], dN [text, draw, subset, f] = change of the summed log-probability of that draw's labels; st_S1, st_I [text, draw, 24, 32, width]; bits [subset, 24, 32], mask, subsets, f, groups, s
usage: inject111.py OUT.npz LO HI [B texts at once] | tiny.   env HOR 2048, CHK 1 (one head at small f against S1; the errors against price_state's), DRAWS 2"""
import os,sys,json,time,types
os.environ.setdefault('S','2048')
import numpy as np,torch,price103 as P,price102 as Q,grad194 as G
C=P.C;A='/SSD/actquant_rloop/';E=os.environ.get;CHK=E('CHK')=='1' or 'tiny' in sys.argv;DR=int(E('DRAWS',2));FS=(.125,.25,.5,1.);SUB=(('HX1017','all'),('I7','all'),('H7','all'),('H7','two'),('H7','rest'));PF=dict(HX1017='E-0183/plans/HX1017.pt',I7='E-0194/I7.pt',H7='E-0194/H7.pt')
X=types.SimpleNamespace(mode=None,x={},cap={},force=False);SW,AW=P.ScanW,P.AttW;P.price_kv=lambda *a:None      # KV units are not priced here
def plans():
    b=lambda f:(lambda q:np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan']);B=np.stack([b(PF[p]) for p,_ in SUB]);return B,np.stack([dict(all=y>0,two=y==2,rest=y!=2)[k] for y,(_,k) in zip(B,SUB)])
def scan(q,k,v,g,be,S,j):
    if X.mode=='rec': X.x[j]=(k,v,g,be)
    if X.mode!='inj' or not (X.force or (X.fac[:,j]!=0).any()): return SW.apply(q,k,v,g,be,S,j)
    k0,v0,g0,b0=X.x[j];S0=X.S[j];n=len(S0);h=torch.arange(32,device=S.device);c=Q.sel(C.const.rows(j,h.repeat(n//32)),P.W);t0=X.tt.repeat_interleave(32);ix=(X.wid[:,j]*n+X.ti[:,None]*32+h).flatten();f=X.fac[:,j].flatten()[:,None,None].to(S);o=torch.empty_like(v)
    M=P.narrow(S0,c,t0-1);p,u=(torch.zeros(n,8,128,device=S.device,dtype=S.dtype) for _ in'pu');cp=[(z,r) for z,r in X.cap.items() if r[0]==j]
    def put(S,e):
        for z,(_,r,w) in cp: X.got.setdefault(z,[]).append(e[w,r].clone())
        return S+f*e.flatten(0,1)[ix]
    S=put(S,M-S0)
    for t in range(len(q)):
        M,p,u,e,_,qe=Q.write(M,p,u,k0[t],v0[t],g0[t],b0[t],t0+t,P.W,c);S=P.adv(S,k[t],v[t],g[t],be[t]);o[t]=(q[t][:,None]@S)[:,0];S=put(S,e+qe)
    return o
def att(q,k,v,li,sc):
    if X.mode!='inj': return AW.apply(q,k,v,li,sc)
    w=torch.stack([k,v]);kv=torch.cat([X.past[li][0][:,X.ti],w],3);of=X.off[li][:,X.ti];l=X.live
    if l.any(): of[:,l,:,C.Sx:]=P.offs(w[:,l],C.first[l]*0-999)
    return torch.cat([P.satt(q[:,:,a:b],*x.unbind(0),M,sc) for a,b,t in P.chunks() for x,M in(AW.mix(kv,of,li,a,b,t),)],2)
P.ScanW=types.SimpleNamespace(apply=scan);P.AttW=types.SimpleNamespace(apply=att,mix=AW.mix)
class Rep(dict):
    def __getitem__(s,j): y=dict.__getitem__(s,j);return y.view(-1,32,128,128)[X.ti].flatten(0,1) if s.st else y[X.ti]
def prices(m,x):
    """window with gradient, rows = texts x draws -> S1, I [text, draw, 24, 32, width], labels [text, draw, HOR]"""
    n=len(x);k=(C.rows,C.X,C.pS,C.ptail,C.past,C.first,C.tt);r=lambda y,d=0:torch.cat([y]*DR,d);C.X=[dict(y,rid=y['rid']+(f'#{d}' if d else '')) for d in range(DR) for y in x];C.rows=[(i,P.SS[0]) for i in range(n*DR)]
    C.pS={j:r(y) for j,y in C.pS.items()};C.ptail={j:r(y) for j,y in C.ptail.items()};C.past={l:[r(y,1) for y in z] for l,z in C.past.items()};C.first,C.tt=r(C.first),r(C.tt);C.off,C.lab,C.frz={},None,False;P.window(m,True,0)
    lab=torch.cat([C.lab[a] for a in sorted(C.lab)],1);f=lambda y:y.view(DR,n,*y.shape[1:]).transpose(0,1);o=f(C.st['S1w'].sum(-1)).cpu().numpy(),f(C.st['I'].sum(-1)).cpu().numpy(),f(lab);C.rows,C.X,C.pS,C.ptail,C.past,C.first,C.tt=k;C.lab=C.st=C.kv=None;return o
@torch.no_grad()
def exact(m):
    X.mode='rec';X.x={};C.off,C.lab,C.frz=({},None,True);c,C.cap=C.cap,{};P.window(m,False);X.mode=None;X.off,X.S,X.tt,X.past,C.frz,C.cap=C.off,C.pS,C.tt,C.past,False,c;C.off={};C.lab=None;return C.win
@torch.no_grad()
def inject(m,x,fac,wid,live,lab):
    """every text gets the same rows (row 0: f = 0) -> kl [text, row, HOR], change of the labels' summed log-probability [text, draw, row], hidden states of row 0"""
    n,R=len(x),len(fac);d=G.dev;assert not fac[0].any();y=lambda a:torch.as_tensor(a,device=d).repeat(n,*[1]*(np.ndim(a)-1));X.fac,X.wid,X.live=y(fac),y(wid),y(live);X.ti=torch.arange(n,device=d).repeat_interleave(R);k=C.pS,C.ptail,C.first;a,b=Rep(C.pS),Rep(C.ptail);a.st,b.st=1,0;C.pS,C.ptail,C.first=a,b,C.first[X.ti];X.mode='inj';X.got={}
    C.mode='win';m.eval();s=P.SS[0];I=torch.tensor([P.ids(z)[s:s+P.HOR] for z in x],device=d)[X.ti];h=m.model(inputs_embeds=m.model.embed_tokens(I),position_ids=(s+torch.arange(P.HOR,device=d)).expand(len(I),-1),use_cache=False).last_hidden_state;X.mode=None;C.pS,C.ptail,C.first=k;h=h.view(n,R,P.HOR,-1);X.h=h if CHK else None
    kl=torch.empty(n,R,P.HOR,dtype=torch.float64,device=d);dn=torch.zeros(n,lab.shape[1],R,dtype=torch.float64,device=d)
    for i in range(n):
        for a in range(0,P.HOR,32):
            l0=lp(m,h[i,0,a:a+32]);p=l0.exp()
            for r in range(R): l=lp(m,h[i,r,a:a+32]);kl[i,r,a:a+32]=(p*(l0-l)).sum(-1);dn[i,:,r]+=(l-l0).gather(1,lab[i,:,a:a+32].T).sum(0)
    e=max(float((lambda l,q:(l.exp()*(l-q)).sum(-1))(lp(m,X.w0[i,a:a+32]),lp(m,h[i,0,a:a+32])).max()) for i in range(n) for a in range(0,P.HOR,32));return kl.cpu().numpy(),dn.cpu().numpy(),e
def lp(m,h): return torch.log_softmax(m.lm_head(h).double(),-1)
def table(B,MK):
    """rows of a text: f = 0; subset x f; live; f = 0 again under the last plan's widths"""
    W=np.array(P.W);o=[(MK[0]*0.,B[0],False)]+[(f*MK[i],B[i],False) for i in range(len(B)) for f in FS]+[(1.*MK[i],B[i],True) for i in range(len(B))]+[(MK[0]*0.,B[-1],False)];return [np.stack([r[0] for r in o]).astype(np.float32),np.stack([np.searchsorted(W,r[1]) for r in o]),np.array([r[2] for r in o])]
def one(u,fs): f=np.zeros((len(u)*len(fs)+1,24,32),np.float32);w=np.zeros(f.shape,int);[(f.__setitem__((1+a*len(fs)+b,j,h),x),w.__setitem__((1+a*len(fs)+b,j,h),iw)) for a,(j,h,iw) in enumerate(u) for b,x in enumerate(fs)];return f,w,np.zeros(len(f),bool)
def batch(m,x,B,MK,chk,tol=.05):
    """-> results, list of failed checks"""
    bad=[];n=len(x);tab=table(B,MK);W=P.W;t0=time.time();say=lambda ok,s:(print('PASS' if ok else 'FAIL',s,flush=True),bad.append(s[:60]) if not ok else 0);lay=sorted(C.only) if C.only else range(24)
    C.cap=None;P.prefix(m,x);assert len(C.rows)==n,'a text too short';unit=[(j,int(np.argmin(B[-1][j]+100*(~MK[2][j]))),W.index(int(B[2][j].min()))) for j in (lay[0],lay[-1])] if chk else [];unit+=[(lay[len(lay)//2],7,1)] if chk else [];C.cap={('S',j,0,h,W[w]):[] for j,h,w in unit} if chk else None
    S1,I,lab=prices(m,x);cap,C.cap=C.cap,None;t1=time.time();X.w0=exact(m);t2=time.time();X.cap={z:(z[1],z[3],W.index(z[4])) for z in cap or ()}
    kl,dn,e0=inject(m,x,*tab,lab);t3=time.time();say(np.isfinite(kl).all(),'finite');lo=kl[:,1:1+len(B)*len(FS):len(FS)].mean(-1).min();say(abs(kl[:,-1].mean(-1)).max()<.01*lo and e0<.01*lo,f'float noise: f = 0 against f = 0 in another row, mean KL {abs(kl[:,-1].mean(-1)).max():.1e}, against the exact window run alone, largest KL {e0:.1e}; smallest mean KL at f = {FS[0]} is {lo:.1e}')
    if chk:
        c,X.cap=X.cap,{};g,X.got=X.got,None;z0=[a[-4:]*(0 if i==0 else 1) for i,a in enumerate(tab)];z0[2][:]=False;hs=[];zz=[]
        for X.force in(True,False): zz.append(inject(m,x,*z0,lab)[0]);hs.append(X.h)
        say(torch.equal(*hs),f'f = 0 with every head\'s errors made and added times 0, against no injection, same rows: hidden states bit for bit equal, KL between them 0');X.cap,X.got=c,g;del hs
        for z,q in cap.items():
            a=torch.stack([e for _,e in q]);b=torch.stack(X.got[z]);r=float((a-b).square().sum()/a.square().sum());say(a.shape==b.shape and r<1e-3,f'errors made again = price_state\'s, layer {z[1]} head {z[3]} {z[4]} bit, {len(a)} errors: other values {int((a!=b).sum())} of {a.numel()}, relative squared difference {r:.1e}')
        X.cap={};s=np.abs(S1[0,0]);u=[tuple(int(y) for y in np.unravel_index(i,s.shape)) for i in np.argsort(-s.ravel())[:3]];fs=(.125,-.125,.03125,-.03125);_,d,_=inject(m,x[:1],*one(u,fs),lab[:1]) if n==1 else (0,0,0)
        for a,q in enumerate(u): v=d[0,0,1+a*4:5+a*4];g=[(v[0]-v[1])/.25,(v[2]-v[3])/.0625];y=S1[0,0][q];w=min(abs(z/y-1) for z in g);say(w<tol,f'one head, layer {q[0]} head {q[1]} {W[q[2]]} bit: S1 {y:+.4e}, change of the labels\' log-probability / f at 1/8, 1/32: {g[0]:+.4e} {g[1]:+.4e}')
    k=len(B)*len(FS);print(f'{n} texts, {len(tab[0])} rows each: prices {t1-t0:.0f} s, exact {t2-t1:.0f} s, injected {t3-t2:.0f} s',f'peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB' if torch.cuda.is_available() else '',flush=True)
    return dict(kl=kl[:,1:1+k].reshape(n,len(B),len(FS),-1).astype(np.float32),kl_live=kl[:,1+k:-1].astype(np.float32),dN=dn[:,:,1:1+k].reshape(n,-1,len(B),len(FS)),dN_live=dn[:,:,1+k:-1],st_S1=S1,st_I=I),bad
def main():
    a=sys.argv[1:]
    if a[0]=='tiny': return tiny()
    out,lo,hi=a[0],int(a[1]),int(a[2]);n=int(a[3]) if len(a)>3 else 1;P.chk();assert P.SS==[2048] and P.KREF==3 and P.KVC=='KIVI';B,MK=plans();T=sorted((r for r in json.load(open(A+'E-0191/specs/n110_I7.json'))['rows'] if r['meta']['lane']=='none'),key=lambda r:r['group']);assert len(T)==32;T=T[lo:hi];print('texts',[t['group'] for t in T],'2-bit heads',[int((b==2).sum()) for b in B],flush=True);m=P.install();C.const=Q.Const();O=[];bad=[]
    for i in range(0,len(T),n):
        o,b=batch(m,T[i:i+n],B,MK,CHK);O.append(o);bad+=b;L=[y['group'] for y in T[:i+n]];print(L[i:],'KL x 1000 by subset and f',(1e3*o['kl'].mean((0,3))).round(2).tolist(),'live',(1e3*o['kl_live'].mean((0,2))).round(2).tolist(),flush=True)
        np.savez(out+'.tmp.npz',**{k:np.concatenate([y[k] for y in O]) for k in O[0]},bits=B,mask=MK,subsets=[f'{p}_{k}' for p,k in SUB],f=FS,widths=P.W,groups=L,s=2048,hor=P.HOR,ok=not bad);os.replace(out+'.tmp.npz',out)
    print('ALL CHECKS PASS' if not bad else f'FAIL {bad}');assert not bad
def tiny():
    """price103.tiny's random model in double, HOR 128, two layers with errors: every check, and one row against price103's own injection (C.inj)"""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as M,Qwen3_5TextConfig as Cf
    P.PB=(0,32,64,128);P.HOR=128;P.SS=[384];P.fp64();torch.manual_seed(1);G.dev='cpu';G.CL=299;c=Cf(vocab_size=300,hidden_size=48,intermediate_size=64,num_hidden_layers=32,num_attention_heads=2,num_key_value_heads=1,head_dim=128);c._attn_implementation='sdpa';md=M(c).double()
    with torch.no_grad(): md.lm_head.weight.mul_(8)
    G.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a,**k:md);m=P.install();C.const=Q.Const(dev='cpu');C.const.z={a:b.double() for a,b in C.const.z.items()};C.only={2,20};rn=np.random.default_rng(0);x=[dict(rid=f'r{i}',prompt_ids=rn.integers(0,298,(37,61)[i]).tolist(),hist=rn.integers(0,298,700).tolist(),meta={}) for i in(0,1)]
    B=np.stack([rn.choice(P.W,(24,32)) for _ in range(3)]);B=B[[0,1,2,2,2]];MK=np.stack([dict(all=y>0,two=y==2,rest=y!=2)[k] for y,(_,k) in zip(B,SUB)]);MK[:,[j for j in range(24) if j not in C.only]]=False
    o,bad=batch(m,x[:1],B,MK,True,1e-3);C.cap={('S',j,0,h,int(B[1,j,h])):[] for j in(2,20) for h in range(32)};C.off,C.lab,C.frz={},None,True;P.window(m);l0=P.window(m,False);C.inj={('S',j):{} for j in(2,20)}      # the whole plan through price103's own injection
    for (_,j,_,h,_),q in C.cap.items():
        for t,(_,e) in enumerate(q): C.inj[('S',j)].setdefault(t-1,[]).append((h,.5*e))
    d=float((P.window(m,False)-l0)[0]);C.inj={};C.cap=None;e=abs(o['dN'][0,0,1,2]/d-1);print('PASS' if e<1e-6 else 'FAIL',f'64 heads at f = .5 through price103\'s own injection: {d:+.6e}, here {o["dN"][0,0,1,2]:+.6e}');bad+=['injection']*int(e>=1e-6)
    s=np.take_along_axis(o['st_S1'][0,0],np.searchsorted(P.W,B[1])[...,None],-1)[...,0][[2,20]].sum();print('plan 2: dN / f by f',(o['dN'][0,0,1]/np.array(FS)).tolist(),'S1',s,'KL / f^2',(o['kl'][0,1].mean(-1)/np.array(FS)**2).tolist())
    b,bb=batch(m,x,B,MK,False);e=float(np.abs(b['kl'][0]-o['kl'][0]).max()/o['kl'][0].max());print('PASS' if e<1e-5 else 'FAIL',f'a text alone = beside another one {e:.1e}');bad+=bb+['two texts']*int(e>=1e-5);print('TINY PASS' if not bad else f'TINY FAIL {bad}');assert not bad
if __name__=='__main__': main()
