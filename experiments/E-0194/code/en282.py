"""en282.py OUT LO HI: step 282: output error of EVERY state head at every (kept key directions, bit width), real store, closed loop, exact inputs, 2,048 tokens after a cut at 4,224. en [text, layer, (error energy, mean relative error across the output, mean relative error), quarter, width, basis, head]. Built from kl281.py."""
import os,sys;OUT,LO,HI=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);sys.argv=sys.argv[:1];HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE)
t=open(os.path.join(HERE,'price271f.py')).read();a="if __name__=='__main__':\n    if A_[0]=='bench'";exec(compile(t[:t.index(a)],os.path.join(HERE,'price271f.py'),'exec'),globals())
import numpy as np
SL=.12;z=np.load('out/f/p279_sets.npz');names=z['names'].tolist();CF=dict(zip(names,z['cfg'].reshape(-1,24,32)));X_=z['w'].reshape(24,32);full=lambda b:np.full((24,32),b);RKS=np.array([128,96,64,32])
RK_=(128,-112,-96,-80,-64,-48,64,48,32,24);NB=len(RK_);EN={}      # 128 = the head's own key coordinates, whole; -r = the r of them with the largest query energy x state energy (texts 0 to 15), the rest dropped, nothing turned; r = turned and mixed
f=np.load('out/f/p277_fit.npz');g=lambda k:torch.tensor(f[k],device='cuda',dtype=torch.float64);tr=lambda m:m/m.diagonal(dim1=-1,dim2=-2).sum(-1)[...,None,None];ev=torch.linalg.eigh(tr(g('kk'))+tr(g('qq')))[1].flip(-1);qr=torch.einsum('jhim,jhik,jhkm->jhm',ev,g('qq'),ev);WG=((qr/qr.log().mean(-1,keepdim=True).exp())**SL).clamp(.417,4.07).float();EV=ev.float()
def mix(j,r):
    # [32, K, K]: row i < r of the store = mixed coordinate i of the kept space
    n=torch.arange(K,device='cuda',dtype=torch.float64);r=torch.tensor(np.asarray(r),device='cuda',dtype=torch.float64)[:,None,None];i,m=n[None,:,None],n[None,None,:];D=torch.cos(np.pi*(2*m+1)*i/(2*r))*torch.sqrt(2/r)*torch.where(i==0,.5**.5,1.)*(i<r)*(m<r)
    s=torch.tensor(np.random.default_rng(j).choice([-1.,1.],(32,1,K)),device='cuda');M=(D*s)@ev[j].transpose(1,2);w=((M@g_qq[j])*M).sum(-1);y=torch.where(w>0,w.clamp_min(1e-300).log(),0.);gm=(y.sum(-1,keepdim=True)/r[:,:,0]).exp();return M.float(),torch.where(w>0,((w/gm).clamp_min(1e-300)**SL).clamp(.417,4.07),1.).float()
g_qq=g('qq');g_ss=g('ss')
def scan(q,k,v,g,be,S,j):
    # one text, exact inputs for every row; every (basis, width) is its own closed loop; error of the head's output, and its part across the output (the head's output is normalised)
    T=len(q);n=NB*32;TT=[torch.eye(K,device='cuda').repeat(32,1,1)];c0=C.const.rows(j,torch.arange(32,device='cuda'));w_=[c0['w']];u_=[c0['U']]
    for r in RK_[1:]:
        if r<0: rk=(torch.einsum('hii->hi',g_qq[j])*torch.einsum('hii->hi',g_ss[j])).argsort(-1,descending=True).argsort(-1);M_,wm=torch.diag_embed((rk<-r).float()),c0['w']
        else: M_,wm=mix(j,[r]*32)
        TT.append(M_);w_.append(wm);u_.append(M_@c0['U'])
    TT=torch.cat(TT);e=lambda y:y.repeat(NB,*[1]*(y.dim()-1));c=Q.sel(C.const.rows(j,torch.arange(32,device='cuda').repeat(NB)),W);cc=(torch.cat(w_),c['psi'],torch.cat(u_),c['h'].to(S.dtype),c['a']);t0=C.tt[:1].repeat_interleave(n);s0=TT@e(S);M=narrow(s0,dict(c,w=cc[0]),t0-1);P=torch.zeros(n,8,K,device='cuda');U=P.clone();zz=torch.zeros(n,V,device='cuda');o=torch.empty_like(v);A=torch.zeros(3,4,len(W),n,device='cuda',dtype=torch.float64);O2=torch.zeros(4,32,device='cuda',dtype=torch.float64)
    for t in range(T):
        S=adv(S,k[t],v[t],g[t],be[t]);o[t]=vm(q[t],S);h=t*4//T
        kk,vv,gg,bb,qq=mv(TT,e(k[t])),e(v[t]),e(g[t]),e(be[t]),mv(TT,e(q[t]))
        _,oo,alt,e0,dl,G_,Cc,U5,AE,Qe,P,U=pre(M,P,U,s0,qq,kk,vv,gg,bb,zz,t0+t,*cc);M=torch.where(rsr(e0,dl,G_,Cc,U5),alt,oo).view(len(W),n,K,V)
        y=e(o[t]);d=torch.einsum('nk,wnkv->wnv',qq,M)+vm(mv(P,qq),U)-y;y2=y.square().sum(-1).clamp_min(1e-30);d2=d.square().sum(-1);x=(d*y).sum(-1)**2/y2;A[0,h]+=d2;A[1,h]+=((d2-x)/y2).clamp_max(4.);A[2,h]+=(d2/y2).clamp_max(4.);O2[h]+=y2[:32]
    EN[j]=((A/(T//4)).view(3,4,len(W),NB,32).cpu().numpy(),(O2/(T//4)).cpu().numpy());return o
class ScanW: apply=staticmethod(scan)
A=rows('r104_0,r104_1','E')[LO:HI];SS[:]=[4224];m=install();C.const=Q.Const();res=[];rid=[]
for x in A:
    prefix(m,[x]);assert len(C.rows)==1;NR=1;rp=lambda y,d:y.repeat_interleave(NR,d);C.first,C.tt=rp(C.first,0),rp(C.tt,0);C.pS={j:y.repeat(NR,1,1) for j,y in C.pS.items()};C.ptail={j:rp(y,0) for j,y in C.ptail.items()};C.past={l:[rp(y,1) for y in p] for l,p in C.past.items()};C.sg={};t1=time.time();s=C.rows[0][1];I=torch.tensor(ids(x)[s:s+HOR],device='cuda').repeat(NR,1);C.mode='win';m.eval()
    with torch.no_grad():
        y=m.model(inputs_embeds=m.model.embed_tokens(I),position_ids=(s+torch.arange(HOR,device='cuda')).repeat(NR,1),use_cache=False).last_hidden_state;o=[]
    res.append(np.stack([EN[j][0] for j in range(24)]));O_=np.stack([EN[j][1] for j in range(24)]);rid.append(x['rid']);o2=globals().setdefault('o2_',[]);o2.append(O_);print(x['rid'],f'{time.time()-t1:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB ERR median relative output error a width (rows 2 3 4 6 8 bit) and basis',np.round(np.median(res[-1][:,2].mean(1),-1).mean(0),4).tolist(),flush=True);np.savez(OUT,en=np.stack(res),o2=np.stack(o2),rids=rid,ranks=RK_,widths=W)
print('ok282')
