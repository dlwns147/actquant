"""price271f.py = price179h.py with the state part made fast (user 12-29 17:5x: improve the kernel or code). Same mathematics, same arguments and environment.
WHY it was slow: price102.rsr walks 128 rows one after another in Python (about 8 kernels a row) at EVERY one of 2,048 writes x 24 layers = some 50 M kernel launches a text, 870 s, GPU at 30 %.
HERE   rsr = one Triton kernel (each column of a head by itself, the 128 rows inside the kernel); the rest of a write, the scan and its adjoint = fused by torch.compile
bench  = microbenchmark and check on random input against price102.write, ScanW.backward (GPU)      cmp A.npz B.npz = relative difference of two price files on common texts"""
import os,sys,time
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);A_=sys.argv[1:]
if A_ and A_[0]=='cmp':
    import numpy as np
    a,b=np.load(A_[1]),np.load(A_[2]);ra,rb=a['rids'].tolist(),b['rids'].tolist();c=[x for x in ra if x in rb];i,j=[ra.index(x) for x in c],[rb.index(x) for x in c];w=0;print('common texts',c)
    for k in a.files:
        if k[:3] in('st_','kv_') and a[k].dtype==np.float64 and len(a[k])==len(ra) and a[k].ndim>3:
            x,y=a[k][i],b[k][j];e=float(np.abs(x-y).max()/np.abs(x).max());m=float(np.median(np.abs(x-y)/np.maximum(np.abs(x),1e-30)));w=max(w,e);print(f'{k:8s} largest difference over largest value {e:.1e}, median relative {m:.1e}')
    print('CMP','PASS' if w<1e-2 else 'FAIL');sys.exit()
import torch,triton,triton.language as tl
t_=open(os.path.join(HERE,'price179h.py')).read();cut="if n_=='__main__': check(";assert t_.count(cut)==1;exec(compile(t_[:t_.index(cut)],'price179h(271f)','exec'),globals())
@triton.jit
def rsrk(e0,dl,G,Cc,U,fl,N,R:tl.constexpr,V_:tl.constexpr,BV:tl.constexpr):
    n=tl.program_id(0);c0=tl.program_id(1)*BV+tl.arange(0,BV);z=tl.zeros((BV,8),dtype=tl.float32);u8=tl.arange(0,8);base=n*R*V_
    for j in range(R):
        i=base+j*V_+c0;u=tl.load(U+n*R*8+j*8+u8)
        f=tl.sum(z*u[None,:],axis=1)*tl.load(G+i)+tl.load(Cc+i)<0
        tl.store(fl+i,f.to(tl.int8));d=tl.load(e0+i)+tl.where(f,tl.load(dl+i),0.);z+=d[:,None]*u[None,:]
def rsr(e0,dl,G,Cc,U):
    N,R,V_=e0.shape;fl=torch.empty(N,R,V_,dtype=torch.int8,device=e0.device);rsrk[(N,V_//32)](e0,dl,G,Cc,U,fl,N,R,V_,32);return fl.bool()
x2,LAM=Q.x2,Q.LAM
import importlib.util as iu
_s=iu.spec_from_file_location('price102f',os.path.join(HERE,'price102.py'));Qf=iu.module_from_spec(_s);sys.modules['price102f']=Qf;_s.loader.exec_module(Qf)
def rnd(y,mant,emin):
    """round half to even to mant mantissa bits, least exponent emin, by bits: torch.compile drops a cast down and back up (.half().float(), fp8), which left the stored scales and queue unrounded (r3603, r3604)"""
    e=((y.view(torch.int32)>>23)&255).clamp_min(emin+127)-mant;st=(e<<23).view(torch.float32);inv=((254-e)<<23).view(torch.float32);return torch.round(y*inv)*st
Qf.hf=lambda z:rnd(z.float(),10,-14)
def fp8b(x): s=x.abs().amax(-1)/448;q=torch.where(s>0,s,torch.ones_like(s));return rnd((x/q[...,None]).clamp(-448,448),3,-6)*s[...,None]
Qf.fp8=fp8b
def pre(M,P,Vq,S,q,k,v,g,be,do,t,w,psi,U,h,a):
    """what price_state does before a write (read error S1r) and Q.write up to the row walk"""
    d=M+P.transpose(1,2)@Vq-S;y=x2(g)*((q[:,None]@d)-((q*k).sum(1)*be)[:,None,None]*(k[:,None]@d));r=(y[:,:,0]*do).sum(-1,dtype=torch.float64)
    HP=x2(g)*(P-x2(be)*k[:,None]*(P@k[...,None]));HR=Qf.fp8(HP);T0=HR[:,0,:,None]*Vq[:,0,None];E=HP[:,0,:,None]*Vq[:,0,None];ph_=Qf.phase(t,psi);L=[];As=[]
    for i,b in enumerate(W):
        m=M[i];A=x2(g)*(m-x2(be)*k[:,:,None]*(k[:,None]@m));As.append(A);T=A+T0;hh=h[i];L.append(Qf.enc(T,b,w,ph_,x2(hh[:,0])*m+x2(hh[:,1])*(A-m)+x2(hh[:,2])*(T-A)))
    o,alt,ok,X=(torch.cat(z) for z in zip(*L));e0=o-X;e1=alt-X;dd=e1*e1-e0*e0;dl=e1-e0;U5=U.repeat(len(W),1,1)
    G_=torch.where(ok,2*LAM*dl,0.);Cc=torch.where(ok,dd.clamp_min(0)+LAM*dd*(U5*U5).sum(-1,keepdim=True),1.)
    bk=be[:,None]*k;ph,vh=Qf.fp8(bk),Qf.fp8(v);Qe=(HR[:,1:]-HP[:,1:]).transpose(1,2)@Vq[:,1:]+ph[:,:,None]*vh[:,None]-bk[:,:,None]*v[:,None]
    return r,o,alt,e0.contiguous(),dl.contiguous(),G_.contiguous(),Cc.contiguous(),U5.contiguous(),torch.stack(As)+E,Qe,torch.cat([HR[:,1:],ph[:,None]],1),torch.cat([Vq[:,1:],vh[:,None]],1)
def post(o,alt,fl,AE,Qe,L,S,k,v,g,be):
    M=torch.where(fl,alt,o).view(AE.shape);z=L*(M-AE+Qe);return M,z.sum((-1,-2),dtype=torch.float64),z.square().sum((-1,-2),dtype=torch.float64),adv(S,k,v,g,be)
def fstep(S,q,k,v,g,be): S=adv(S,k,v,g,be);return S,(q[:,None]@S)[:,0]
vm=lambda y,M:(y[:,None]@M)[:,0];mv=lambda M,y:(M@y[...,None])[...,0]
def sstep(S,k,v,g,be): kS=vm(k,S);r=v-g[:,None]*kS;w=be[:,None]*r;return kS,r,w,torch.baddbmm(x2(g)*S,k[:,:,None],w[:,None])
def bstep(L,S1,S,kS,r,w,q,k,g,be,do):
    dq=mv(S1,do);L=torch.baddbmm(L,q[:,:,None],do[:,None]);c0=vm(k,L);c=-(be*g)[:,None]*c0;dk=mv(L,w)+mv(S,c);dg=(L*S).sum((1,2))-be*(kS*c0).sum(1)
    return dq,dk,be[:,None]*c0,dg,(r*c0).sum(1),torch.baddbmm(x2(g)*L,k[:,:,None],c[:,None])
if not os.environ.get('NOCOMPILE'): pre,post,fstep,sstep,bstep=(torch.compile(f,dynamic=False) for f in(pre,post,fstep,sstep,bstep))
def price_state(j,q,k,v,g,be,S,do,Lw):
    if not STATE: return
    assert C.cap is None and C.only is None;n=len(S);R=n//32;hh=torch.arange(32,device=S.device).repeat(R);c=Q.sel(C.const.rows(j,hh),W);t0=C.tt.repeat_interleave(32);T=C.st;V_=lambda z:z.view(len(W),R,32).permute(1,2,0)
    def add(s,g2,k_,p): s=V_(s);T['G'][:,j,...,k_]+=V_(g2);T['I'][:,j,...,k_]+=s*s;T['S1w'][:,j,...,p]+=s
    M=narrow(S,c,t0-1);z=Lw[0]*(M-S);add(z.sum((-1,-2),dtype=torch.float64),z.square().sum((-1,-2),dtype=torch.float64),0,0);P=torch.zeros(n,8,K,device=S.device,dtype=S.dtype);U=torch.zeros(n,8,V,device=S.device,dtype=S.dtype);cc=(c['w'],c['psi'],c['U'],c['h'].to(S.dtype),c['a'])
    for t in range(len(q)):
        p=part(t);r,o,alt,e0,dl,G_,Cc,U5,AE,Qe,P,U=pre(M,P,U,S,q[t],k[t],v[t],g[t],be[t],do[t],t0+t,*cc);T['S1r'][:,j,...,p]+=V_(r)
        M,s,g2,S=post(o,alt,rsr(e0,dl,G_,Cc,U5),AE,Qe,Lw[t+1],S,k[t],v[t],g[t],be[t]);add(s,g2,1,1+p)
def fwd(ctx,q,k,v,g,be,S,j):
    assert not C.inj;T=len(q);ctx.j=j;o=torch.empty_like(v);sv=torch.empty(-(-T//SG),*S.shape,device=S.device,dtype=S.dtype)
    for t in range(T):
        if t%SG==0: sv[t//SG]=S
        S,o[t]=fstep(S,q[t],k[t],v[t],g[t],be[t])
    ctx.save_for_backward(q,k,v,g,be,sv);return o
def bwd(ctx,do):
    q,k,v,g,be,sv=ctx.saved_tensors;T=len(q);dq,dk,dv,dg,db=(torch.empty_like(z) for z in(q,k,v,g,be));L=torch.zeros_like(sv[0]);Lw=torch.empty(T+1,*L.shape,device=L.device,dtype=L.dtype)
    for i in range(len(sv)-1,-1,-1):
        a,b=i*SG,min(T,(i+1)*SG);S=sv[i].clone();st=[]
        for t in range(a,b): y=sstep(S,k[t],v[t],g[t],be[t]);st.append((S,*y[:3]));S=y[3]
        for t in range(b-1,a-1,-1): S1,(S,kS,r,w)=S,st.pop();Lw[t+1]=L;dq[t],dk[t],dv[t],dg[t],db[t],L=bstep(L,S1,S,kS,r,w,q[t],k[t],g[t],be[t],do[t])
    Lw[0]=L;price_state(ctx.j,q,k,v,g,be,sv[0],do,Lw);return dq,dk,dv,dg,db,None,None
class ScanF(torch.autograd.Function): forward=staticmethod(fwd);backward=staticmethod(bwd)
def bench():
    global HOR,PB
    HOR,PB=256,(0,64,128,256);T,n=HOR,32;dev='cuda';torch.manual_seed(0);R=lambda *s:torch.randn(*s,device=dev);C.inj={};C.cap=None;C.const=Q.Const();C.tt=torch.tensor([300],device=dev);kk=R(T,n,K);kk=kk/kk.norm(dim=-1,keepdim=True);y=[a.requires_grad_() for a in(kk.roll(3,0)+R(T,n,K)/K**.5,kk.clone(),R(T,n,V),.85+.15*torch.rand(T,n,device=dev),torch.rand(T,n,device=dev))];S=R(n,K,V)*.2;ns={};o=[]
    exec(s_old,ns_:=dict(globals()));z=lambda *a:torch.zeros(1,24,32,5,*a,dtype=torch.float64,device=dev)
    for name,f in(('new, compile',ScanF),('new',ScanF),('old',ns_['ScanW'])):
        C.st=dict(G=z(2),I=z(2),S1w=z(1+np_()),S1r=z(np_()));torch.cuda.synchronize();t0=time.time();O=f.apply(*y,S,5);torch.cuda.synchronize();t1=time.time();gr=torch.autograd.grad(torch.tanh(O).sum(),y);torch.cuda.synchronize();t2=time.time();print(f'{name}: forward {1e3*(t1-t0)/T:.2f} ms a token, backward and price {1e3*(t2-t1)/T:.2f}',flush=True);o.append((O,*gr,*C.st.values()))
    e=[float((a-b).abs().max()/b.abs().max()) for a,b in zip(o[1],o[2])];print('largest difference: output, 5 gradients, G I S1w S1r',[f'{v:.0e}' for v in e]);print('BENCH','PASS' if max(e)<1e-2 else 'FAIL')
i_=s.index('def adv(');j_=s.index('# ---------------------------------------------------------------- one batch of texts');s_old=s[i_:j_]
if __name__=='__main__':
    if A_[0]=='bench': bench()
    else: ScanW=ScanF;main()
