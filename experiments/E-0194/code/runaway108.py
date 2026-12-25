"""runaway108.py (step 108): which state head runs away at which width. Exact path = price103.py's reference run (FP32 state, KV 3 bit behind the engine's window), the 32 texts of step 103, writes s .. s + T - 1 (s 2,048, T 4,096); inputs k, v, g, b of every write are taken from it.
For all 24 x 32 heads and widths 2 3 4 6 8, all driven by the EXACT inputs; codec = price102.write (compensation of the uniform maps, refit scales, quad phase, RSR 32, FP8 queue of 8):
  closed  the codes at s (= the engine's narrow(): count TT - 1, no compensation, queue emptied), then the deployed write on its own stored state. Error = stored total (matrix + queue) - exact state
  open    the same conversion error, then D <- (exact write's linear map) D + e_t. e_t = error of ONE deployed write made from the exact state before write t (exact matrix part + exact queue of the last 8 writes since s). By the linearity of the exact write the closed error obeys the same
          recursion with the errors made from its own stored state, so closed and open differ by nothing but where the rounding is done. OPEN picks how e_t is made, every name given is saved:
            raw   the write as deployed, compensation included, on the exact (never rounded) matrix part = the frozen text of plan.md read literally. Such a matrix takes a whole fresh rounding error at every write, a state on its grid does not (recorded inputs, 256 writes, 4 bit:
                  error energy made per write 1.64 raw, .40 grid, .38 closed): raw pushes a = closed / open down, the more the fewer the bits
            pure  as raw without the compensation: rounding error alone. The compensation makes up for updates lost inside the rounding step of a state that lies on its grid; an exact state loses none, so in raw it is an error of its own that adds up with one sign
            grid  the exact matrix part is first put on the width's grid (one encode), as price75.py's price does (WARM 1; its 2-bit value wants 8 writes there): one more encode
OUT.npz [text, mark, layer, head, width]: ec closed, eo [.., open] squared errors; wc, wo sum of |e_t|^2 up to the mark (error made per write, not carried); sc, so rms code step of the last encode: closed state, exact state; S2 [text, mark, layer, head]; marks 0 64 256 1024 2048 4096
Checks: marks at 0 equal; the exact recursion here ends on the forward's own state; finite. `cpu`: no rounding -> no error; the carry identity; a loop with a known feedback gain found again by read108.py. `kern`: this write against the deployed kernels (cmp191.step_cmp), same inputs, uniform width, codes and scales
usage: runaway108.py OUT.npz LO HI [B texts at once] | cpu | kern [cpu].   env S 2048, T 4096, LG 24 (layers at once), OPEN raw,grid, WS 2,3,4,6,8 (split by width), SPEC"""
import os,sys,json,time,types,numpy as np,torch
E=os.environ.get;S_,T_=int(E('S',2048)),int(E('T',4096));LG=int(E('LG',24));OPEN=E('OPEN','raw,grid').split(',');WS=[int(x) for x in E('WS','2,3,4,6,8').split(',')];MARK=(0,64,256,1024,2048,4096);K=V=128
os.environ['S']='2048';import price103 as P,price102 as Q,grad194 as G
assert set(OPEN)<={'raw','pure','grid'} and set(WS)<=set(Q.W) and Q.KAP==.5 and Q.TAU==.05
import inspect
STEP=types.SimpleNamespace(log=None,sc=None)      # sc: list that gets the two scale factors of every encode (kern)
def tapped():
    """price102.enc with two more lines: the rms code step of the encode is noted while STEP.log is a list"""
    s=inspect.getsource(Q.enc);a='return out,dec(za),';assert s.count(a)==1;exec(s.replace(a,'STEP.log is not None and STEP.log.append(sp.expand(-1,K,V).square().mean((1,2)).sqrt());STEP.sc is not None and STEP.sc.append((r.expand(-1,K,V),c));'+a),Q.__dict__)
Q.STEP=STEP;tapped()
x2=Q.x2;n2=lambda y:y.square().sum((-1,-2),dtype=torch.float64)
def lin(D,k,g,be): return x2(g)*(D-x2(be)*k[:,:,None]*(k[:,None]@D))
def place(S,ws,c,t):
    """the engine's conversion of the whole state (= price103.narrow, any widths)"""
    d=Q.phase(t,c['psi']);return torch.stack([Q.enc(S,b,c['w'],d)[0].to(S.dtype) for b in ws])
def loop(k,v,g,be,S,t0,c,ws,marks,opens):
    """k, v [T, n, 128], g, be [T, n], S [n, K, V] exact before write 0, t0 [n] encode count of write 0; -> dict of [marks, n, widths ..], exact end state"""
    n=len(S);z=lambda:torch.zeros(n,8,K,device=S.device,dtype=S.dtype);STEP.log=[];M=place(S,ws,c,t0-1);nw=len(ws);s0=torch.stack(STEP.log[-nw:]);D=[(M-S) for _ in opens];p,u,pe,ue=z(),z(),z(),z();o={a:[] for a in('ec','eo','wc','wo','sc','so','S2')};wc=n2(M-S);wo=[wc.clone() for _ in opens]
    c0=dict(c,h=c['h']*0);sc,so=s0,[s0 for _ in opens];T=max(marks)
    def note(): o['ec'].append(n2(M+p.transpose(1,2)@u-S));o['eo'].append(torch.stack([n2(d) for d in D],-1));o['wc'].append(wc.clone());o['wo'].append(torch.stack(wo,-1).clone());o['sc'].append(sc);o['so'].append(torch.stack(so,-1));o['S2'].append(n2(S))
    if 0 in marks: note()
    for t in range(T):
        x=(k[t],v[t],g[t],be[t]);at=t+1 in marks;STEP.log=[] if at else None;tt=t0+t
        for i,a in enumerate(opens):
            e=Q.one(S,pe,ue,[y[:,None] for y in x],tt,ws,c0 if a=='pure' else c,int(a=='grid'))[0]
            D[i]=x2(x[2])*(D[i]-x2(x[3])*x[0][:,:,None]*(x[0][:,None]@D[i]))+e;wo[i]+=n2(e)
            if at: so=[*so[:i],torch.stack(STEP.log[-nw:]),*so[i+1:]]
        M,p,u,e,_,q=Q.write(M,p,u,*x,tt,ws,c);wc+=n2(e+q);S=P.adv0(S,*x);pe=torch.cat([lin(pe.transpose(1,2),*(x[0],x[2],x[3])).transpose(1,2)[:,1:],(x[3][:,None]*x[0])[:,None]],1);ue=torch.cat([ue[:,1:],x[1][:,None]],1)
        if at: sc=torch.stack(STEP.log[-nw:]);note()
    STEP.log=None;return {a:torch.stack(b) for a,b in o.items()},S
P.adv0=P.adv
def lay(y,nl,B):
    """[marks, (width,) layers x texts x 32, ..] -> [text, mark, layer, head, (width, ..)]"""
    z=y if y.dim()==2 else y.movedim(1,2);return z.reshape(len(z),nl,B,32,*z.shape[2:]).movedim(2,0)
# ---------------------------------------------------------------- exact path
R=types.SimpleNamespace(j=None,t=0,x={},on=False)
def adv(S,*x):
    if S_<=R.t<S_+T_: [a.append(y) for a,y in zip(R.x[R.j],x)]
    R.t+=1;return P.adv0(S,*x)
def model():
    m=P.install();P.adv=adv;P.SS=[S_,S_+T_]
    def fw(self,j,x): R.j,R.t=j,0;R.x[j]=[[],[],[],[]];o=P.fw(self,j,x);R.x[j]=[torch.stack(y) for y in R.x[j]];return o
    G.fw=fw;m.eval();return m
@torch.no_grad()
def path(m,X):
    """exact forward of S + T tokens -> per layer k, v, g, b [T, texts x 32, ..]; states before token s and after the last write"""
    C=P.C;C.X=X;C.off,C.inj,C.lab={},{},None;C.tail,C.S,C.KV={},{},{};R.x={};n=S_+T_;C.mode='full';C.plen=[len(x['prompt_ids']) for x in X];I=torch.tensor([P.ids(x)[:n] for x in X]);assert I.shape[1]==n and max(C.plen)<=S_-256
    m.model(inputs_embeds=m.model.embed_tokens(I.to(G.dev)),use_cache=False);S=C.S;C.S=C.tail=C.KV=None;return R.x,S
@torch.no_grad()
def batch(m,X,const,marks,ws=WS,opens=OPEN):
    I,S=path(m,X);B=len(X);tc=torch.tensor([-(-a//128)-a+S_ for a in P.C.plen],device=G.dev);out=[];worst=0.
    for a in range(0,24,LG):
        js=range(a,min(24,a+LG));k,v,g,be=(torch.cat([I[j][i] for j in js],1) for i in range(4));h=torch.arange(32,device=G.dev).repeat(B);cs=[Q.sel(const.rows(j,h),ws) for j in js];c={x:torch.cat([y[x] for y in cs],1 if x in 'ha' else 0) for x in cs[0]}
        for j in js: del I[j]
        o,e=loop(k,v,g,be,torch.cat([S[j][S_].view(-1,K,V) for j in js]),tc.repeat_interleave(32).repeat(len(js)),c,ws,marks,opens)
        if max(marks)==T_: r=torch.cat([S[j][S_+T_].view(-1,K,V) for j in js]);worst=max(worst,float((e-r).abs().amax((1,2)).div(r.abs().amax((1,2)).clamp_min(1e-30)).max()))
        out.append({x:lay(y,len(js),B).cpu().numpy() for x,y in o.items()});del k,v,g,be,c
    return {x:np.concatenate([y[x] for y in out],2) for x in out[0]},worst
def main():
    a=sys.argv[1:]
    if a[0] in('cpu','kern'): return globals()[a[0]](*a[1:])
    out,lo,hi=a[0],int(a[1]),int(a[2]);B=int(a[3]) if len(a)>3 else 1;marks=[t for t in MARK if t<=T_];sp=E('SPEC','r104_0,r104_1');assert P.KREF==3 and P.KVC=='KIVI' and marks[-1]==T_ and os.path.basename(out)
    A=P.rows(sp,'E');X=A[lo:hi];print('texts',len(A),'taken',len(X),'widths',WS,'open',OPEN,flush=True);assert X;m=model();const=Q.Const();O=[];bad=[]
    for i in range(0,len(X),B):
        t0=time.time();torch.cuda.reset_peak_memory_stats();r,w=batch(m,X[i:i+B],const,marks);O.append(r);nf=sum(int((~np.isfinite(y)).sum()) for y in r.values());z=float(np.abs(r['ec'][:,0,...,None]-r['eo'][:,0]).max());q=lambda y:np.median(y,(0,2,3));bad+=['not finite']*(nf>0)+['closed is not open at 0']*(z>0)+['exact state']*(not w<1e-4)
        print(i,len(X),f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB; exact state against the forward {w:.1e}; closed - open at 0: {z:.1e}; not finite {nf}; median relative squared error at the last mark, closed',(q(r['ec']/r['S2'][...,None])[-1]).round(5).tolist(),'open',(q(r['eo']/r['S2'][...,None,None])[-1]).round(5).tolist(),flush=True)
        np.savez(out+'.tmp.npz',**{k:np.concatenate([y[k] for y in O]) for k in O[0]},marks=marks,widths=WS,open=OPEN,s=S_,rids=[x['rid'] for x in X[:i+B]],groups=[x['group'] for x in X[:i+B]],plen=[len(x['prompt_ids']) for x in X[:i+B]],spec=sp);os.replace(out+'.tmp.npz',out)
    print('ALL CHECKS PASS' if not bad else f'FAIL (output written) {sorted(set(bad))}');assert not bad
# ---------------------------------------------------------------- tests
def toy(n,T,seed=0,dt=torch.float32,mem=.97):
    g=torch.Generator().manual_seed(seed);r=lambda *s:torch.randn(*s,generator=g,dtype=dt);k=r(T,n,K);k=k/k.norm(dim=-1,keepdim=True);S=r(n,K,6)@r(n,6,V)*.3+.2*r(n,K,V);return k,r(T,n,V)*.5,mem+(1-mem)*torch.rand(T,n,generator=g,dtype=dt),.1+.8*torch.rand(T,n,generator=g,dtype=dt),S
@torch.no_grad()
def cpu():
    import tempfile,read108 as RD
    c=Q.rand_const('cpu').rows(5,torch.arange(8));W=list(Q.W);n=8;t0=torch.arange(8)*37+40;mk=(0,16,64);k,v,g,be,S=toy(n,64)
    y=P.narrow(S,c,t0-1);assert torch.equal(y,place(S,W,c,t0-1));o,end=loop(k,v,g,be,S,t0,c,W,mk,['raw','pure','grid']);z=S
    for t in range(64): z=P.adv0(z,k[t],v[t],g[t],be[t])
    assert torch.equal(z,end) and torch.equal(o['ec'][0][...,None].expand_as(o['eo'][0]),o['eo'][0]) and all(torch.isfinite(q).all() for q in o.values()) and (o['ec'][1:]>0).all() and torch.equal(o['sc'][0],o['so'][0][...,0]);print('[cpu] conversion = price103.narrow; closed = open at mark 0; exact recursion = price103.adv; median relative squared error by width at 64 writes: closed',[round(float(q),5) for q in (o['ec'][-1]/o['S2'][-1]).median(1)[0]],'open raw, pure, grid',[[round(float(p),5) for p in q] for q in (o['eo'][-1]/o['S2'][-1][:,None]).median(1)[0]])
    # carry: closed error = conversion error + own write errors carried by the exact map; open = the same with each write made from the exact state, matrices explicit
    M=place(S,W,c,t0-1);D=M-S;Do=D.clone();p=u=torch.zeros(n,8,K);St=S;past=[]
    for t in range(16):
        x=(k[t],v[t],g[t],be[t]);A=M+p.transpose(1,2)@u;M,p,u,*_=Q.write(M,p,u,*x,t0+t,W,c);now=M+p.transpose(1,2)@u;D=lin(D.flatten(0,1),*(y.repeat(5,*[1]*(y.dim()-1)) for y in(x[0],x[2],x[3]))).view_as(D)+now-torch.stack([P.adv0(a,*x) for a in A])
        Pe=torch.zeros(n,8,K);Ve=torch.zeros(n,8,V)
        for q,(a,b) in enumerate(past[-8:]): Pe[:,8-len(past[-8:])+q],Ve[:,8-len(past[-8:])+q]=a,b
        Y,pp,uu,*_=Q.write((St-Pe.transpose(1,2)@Ve)[None].expand(5,-1,-1,-1),Pe,Ve,*x,t0+t,W,c);S1=P.adv0(St,*x);Do=torch.stack([lin(d,x[0],x[2],x[3]) for d in Do])+Y+pp.transpose(1,2)@uu-S1;St=S1;past=[(lin(a[:,:,None],x[0],x[2],x[3])[:,:,0],b) for a,b in past]+[(x[3][:,None]*x[0],x[1])]
    e1=float((n2(D)/o['ec'][1]-1).abs().max());e2=float((n2(Do)/o['eo'][1][...,0]-1).abs().max());print(f'[cpu] carried write errors give the closed error within {e1:.1e}, the open one within {e2:.1e} (matrices explicit, 16 writes, 5 widths)');assert max(e1,e2)<1e-3
    # no rounding
    cd,f8,pl=Q.coded,Q.fp8,globals()['place'];Q.coded=lambda xs,ws,w,t,psi,U,corr=None:(STEP.log is not None and STEP.log.extend([torch.ones(len(xs[0]))]*len(ws)),torch.stack(list(xs)))[1];Q.fp8=lambda x:x;globals()['place']=lambda S,ws,c,t:(STEP.log.extend([torch.ones(len(S))]*len(ws)),S[None].expand(len(ws),-1,-1,-1))[1]
    q,_=loop(k,v,g,be,S,t0,c,W,mk,['raw','grid']);e=max(float((q[a]/(q['S2'][:,None] if a=='ec' else q['S2'][:,None,:,None])).max()) for a in('ec','eo'));print(f'[cpu] no rounding: largest relative squared error, closed and open {e:.1e}');assert e<1e-10
    # known feedback: every encode multiplies what it is given by 1 + gam; be = 0, g = 1: closed ((1 + gam)^t - 1) S, open t gam S
    gam=torch.full((5,768),1e-5);gam[2,[3,40,700]]=torch.tensor([.0015,.003,.0012]);gam[0,9]=.002;MK=(0,64,256,1024,2048,4096);big=4097;Q.coded=lambda xs,ws,w,t,psi,U,corr=None:(STEP.log is not None and STEP.log.extend([torch.ones(len(xs[0]))]*len(ws)),torch.stack([x*(1+gam[i,:,None,None]) for i,x in enumerate(xs)]))[1]
    k,v,_,_,S=toy(768,1);torch.set_default_dtype(torch.float64);gam=gam.double();S=S[:,:2,:2].double();Kq=Q.K;f=lambda y,*s:y.double()[...,:2].expand(4096,*s);glo=globals();k0,v0=glo['K'],glo['V'];glo['K']=glo['V']=2
    q,_=loop(f(k,768,2),f(v,768,2),torch.ones(4096,768),torch.zeros(4096,768),S,torch.full((768,),40),dict(w=None,psi=None,U=None,h=torch.zeros(5,768,3),a=torch.zeros(5,768,3)),W,MK,['raw']);glo['K'],glo['V']=k0,v0;torch.set_default_dtype(torch.float32);Q.coded,Q.fp8,globals()['place']=cd,f8,pl
    r=lambda y:np.repeat(lay(y,24,1).numpy(),3,0);d=tempfile.mkdtemp();f_=d+'/t.npz';np.savez(f_,**{a:r(b) for a,b in q.items()},marks=MK,widths=W,open=['raw'],groups=['a','b','c'])
    a,run,_=RD.judge(RD.load([f_]),'raw');T=np.array(MK[1:]);want=lambda x:(((1+x)**T-1)/(T*x))**2;G_=gam.numpy();hit={(int(l),int(h),W[w]) for l,h,w in zip(*np.nonzero(run))};truth={(i//32,i%32,W[w]) for w in range(5) for i in range(768) if want(G_[w,i])[3]>=4 and want(G_[w,i])[3]>want(G_[w,i])[1]};er=max(float(np.abs(a[1:,i//32,i%32,w]/want(G_[w,i])-1).max()) for w,i in((2,3),(2,40),(2,700),(0,9),(3,5)));print(f'[cpu] known feedback gain through this loop and read108.judge: runaway pairs {sorted(hit)}, a(t) of 5 pairs within {er:.1e} of the closed form');assert hit==truth=={(0,3,4),(1,8,4),(21,28,4),(0,9,2)} and er<1e-6
    print('[cpu] ALL PASS')
def ties():
    """price102.rsr that also notes how near to zero each of its choices was: |sum| / sum of the sizes of its terms, [n, K, V]"""
    s=inspect.getsource(Q.rsr);a='f=(z*uj).sum(-1).mul_(G[j]).add_(C[j])<0;';assert s.count(a)==1;d=dict(Q.__dict__);d['MG']=mg=[]
    exec(s.replace(a,'y_=(z*uj).sum(-1).mul_(G[j]);f=(y_+C[j])<0;MG.append((y_+C[j]).abs()/((z*uj).abs().sum(-1)*G[j].abs()+C[j].abs()).clamp_min(1e-30));'),d);return d['rsr'],mg
@torch.no_grad()
def kern(where='cuda'):
    """uniform width w, layers 0 and 14: codes made by the engine's own conversion (ls126._write), then N deployed writes; every stored byte is unpacked and set against price102.write fed the same inputs. A write may differ from the kernel's by the last bit of a scale stored in half precision, or by a choice of the RSR sweep that lies on a tie (sums in another order); from there two chains part code by code, so the chain is judged by its error against the exact state (within 5 %)"""
    os.environ.setdefault('E93_MF','1');import replay104 as A,sw194 as SW,test190s1 as TS,replay187 as RP,gdn126 as GD,ls126,d170;C,BN=A.C,A.BN;dev=torch.device(where);const=Q.Const(dev=where);H,Hk,N=8,4,int(E('KN',6));alive=[]      # alive: the engine keeps layouts by id(), a freed one's id comes back
    if where=='cpu':
        import trishim190 as TR,fitref168;f0=TR.fake
        def fake():      # = replay104.cpu
            m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
        TR.fake=fake;md=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k'));fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;GS=md.gdn126s;C.K9=md.cmp191k;BN.G9=md.gdn190r
    else: import gdn126s as GS
    bad=[]
    for j in(0,14):
        d170.NLAY[0]=j+1      # the engine counts a write after its last layer
        c0=const.rows(j,torch.arange(H,device=dev));UT=torch.tensor(np.load(BN.TAB)['UT'])[:,j,:H].contiguous().to(dev);assert torch.equal(UT[0][...,:8].float(),c0['U'])
        for b in WS:
            c=Q.sel(c0,[b]);L=GD.Lay(torch.full((H,),b),c0['w'].cpu(),dev);u8=torch.uint8;z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t,device=dev);d=dict(codes=z(1,L.NB,t=u8),aux=z(1,L.NA,t=torch.float16),qp=z(1,8,H,K,t=u8),qps=z(1,8,H),qv=z(1,8,H,V,t=u8),qvs=z(1,8,H),f32=z(1,H,K,V),mode=torch.full((1,),2,dtype=torch.int32,device=dev));S=toy(H,1,j)[4].to(dev);d['f32'][0]=S;alive.append((L,d));t0=300
            d170.TT=d170.SB=torch.full((1,),t0,dtype=torch.int32,device=dev);C.CS.clear();C.BUF.clear();C.CO={j:c['h'][0].cpu().numpy()};BN.S.ut={j:UT};BN.S.st={j:z(1,H,3)};ss=types.SimpleNamespace(lay={j:L},dev=dev,base=types.SimpleNamespace(plan={j:(torch.full((H,),b),c0['w'].cpu())},_pd={},group=32));A.narrow(ss,{j:d},0);d['mode'][0]=2
            tt=torch.full((H,),t0,device=dev);M=place(S,[b],c,tt-1);p=u=z(H,8,K);f8=lambda n,s:(d[n][0].view(torch.float8_e4m3fn).float()*d[s][0][...,None]).transpose(0,1);per=GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max']);SSc=z(1,H,K,V);mat=lambda t:SW.mat(L,d,0,j,t);same=[int((mat(t0-1)!=M[0]).sum())];each=[];top=ulp=0.;hw=un=tie=0;St=S
            for i in range(N):
                old=(mat(t0+i-1),f8('qp','qps'),f8('qv','qvs'));inp=TS.inputs(1,H,Hk,dev,100*b+i);o=z(H,V,t=torch.bfloat16);C.step_cmp(GS,None,j,*inp,o,L,d,SSc,True,1,H,Hk,K,V,8,4,{},per);kk=RP.l2n(inp[1].view(Hk,K).float()).repeat_interleave(H//Hk,0);x=(kk,inp[2].view(H,V).float(),inp[3].view(H).float().exp(),inp[4].view(H).float())
                M,p,u,*_=Q.write(M,p,u,*x,tt+i,[b],c);now=mat(t0+i);same.append(int((now!=M[0]).sum()));STEP.sc=[];f0_=Q.rsr;Q.rsr,mg=ties();Y,p1,u1,*_=Q.write(old[0][None],old[1],old[2],*x,tt+i,[b],c);Q.rsr=f0_;(rf,cf),=STEP.sc;STEP.sc=None;mg=torch.stack(mg,1);rk,ck=(torch.stack(q).to(dev) for q in list(zip(*(TS.unpack(L,d,0,h) for h in range(H))))[1:]);ds=torch.maximum((rf/rk-1).abs().nan_to_num().flatten(1).amax(1),(cf/ck-1).abs().nan_to_num().flatten(1).amax(1));y=(now!=Y[0]).flatten(1).any(1);each.append(int((now!=Y[0]).sum()));hw+=int(y.sum());
                for h_ in (y&(ds==0)).nonzero()[:,0].tolist():      # same scales: a choice of the sweep on a tie, then the rows below it in that column
                    w_=(now!=Y[0])[h_];cols=w_.any(0).nonzero()[:,0];first=w_[:,cols].float().argmax(0);g_=mg[h_,first,cols];lv=((now-Y[0])[h_]/(rk[h_]*ck[h_]).expand(K,V))[w_].abs();un+=int(not float(g_.max())<1e-4);tie+=1
                    print(f'[kern] same scales, layer {j} width {b} write {i} head {h_}: {int(w_.sum())} values in {len(cols)} columns, {float(lv.min()):.3f} to {float(lv.max()):.3f} code steps apart; first choice that differs in each column: distance from a tie {[float("%.1e"%q) for q in g_.tolist()[:6]]}, median of all choices {float(mg[h_].median()):.1e}')
                ulp=max(ulp,float(ds.max()));top=max(top,float((f8('qp','qps')-p1).abs().max()),float((f8('qv','qvs')-u1).abs().max()));St=P.adv0(St,*x)
            e1=n2(now+f8('qp','qps').transpose(1,2)@f8('qv','qvs')-St);e2=n2(M[0]+p.transpose(1,2)@u-St);er=float((e2/e1-1).abs().max());rel=float((now-M[0]).square().sum()/now.square().sum())
            print(f'[kern] layer {j} width {b}, {N} writes, {H*K*V} stored values: conversion bit for bit other {same[0]}; each write from the kernel\'s own state: {sum(each)} values other, in {hw} of {N*H} head-writes, {tie} of them with the same stored scales ({un} not explained by a tie in the sweep), scales within {ulp:.1e} (last bit of half precision 9.8e-4); queue within {top:.1e}; own chain, values other after each write {same[1:][:6]}, relative squared difference at the end {rel:.1e}; closed-loop error against the kernel\'s, per head, within {100*er:.2f} %',flush=True)
            if same[0] or un or ulp>1e-3 or hw>max(1,.05*N*H) or sum(each)>2e-3*N*H*K*V or top>2e-6 or er>.05: bad.append((j,b))
    print('[kern] '+('PASS' if not bad else f'FAIL {bad}'));assert not bad
if __name__=='__main__': main()
