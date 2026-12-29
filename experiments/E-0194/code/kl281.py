"""kl281.py OUT LO HI: step 281 = kl280.py with the kept coordinates MIXED inside the subspace (random signs, then an orthonormal cosine transform of size r): the subspace, bytes and error of the rank cut stay, but every stored row holds the same share of energy and of what queries read, as in the model's own key coordinates. Step 280, rank AND width of a state head in the store that saves the bytes: the state, keys and queries of a head are turned once (basis = eigenvectors of kk' + qq', each over its trace, texts 0 to 15), only the first r coordinates are written, rounded (deployed closed loop, write queue) and read. KL(exact || row), 2,048 tokens after a cut at 4,224.
 W X's end widths, WR the same turned at rank 128, W4 W6 the same widths with step 279's ranks E4, E6; one plan for all heads: b2 (2 bit, whole), r64b4, r32b8, r32b4, r32b2. Codec constants in the turned coordinates: row weights by the codec's own power of the queries' second moment (SL, fitted on the file's weights), read vectors turned; law constants as in the file"""
import os,sys;OUT,LO,HI=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);sys.argv=sys.argv[:1];HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE)
t=open(os.path.join(HERE,'price271f.py')).read();a="if __name__=='__main__':\n    if A_[0]=='bench'";exec(compile(t[:t.index(a)],os.path.join(HERE,'price271f.py'),'exec'),globals())
import numpy as np
SL=.12;z=np.load('out/f/p279_sets.npz');names=z['names'].tolist();CF=dict(zip(names,z['cfg'].reshape(-1,24,32)));X_=z['w'].reshape(24,32);full=lambda b:np.full((24,32),b);RKS=np.array([128,96,64,32])
PL={'W':(X_,full(128),0),'WR':(X_,full(128),1),'W4':(X_,RKS[CF['E4']],1),'W6':(X_,RKS[CF['E6']],1),'b2':(full(2),full(128),0),'r64b4':(full(4),full(64),1),'r32b8':(full(8),full(32),1),'r32b4':(full(4),full(32),1),'r64b6':(full(6),full(64),1)}      # row: (width a head, rank a head, rotated coordinates?)
ROW=['R']+list(PL);NR=len(ROW);NQ=len(PL);BY={8:19008,6:14912,4:10816,3:8768,2:7488}
for n,(b,r,_) in PL.items(): print('state bytes',n,sum(1344+(BY[int(x)]-1344)*int(y)//128 for x,y in zip(b.ravel(),r.ravel())),flush=True)
f=np.load('out/f/p277_fit.npz');g=lambda k:torch.tensor(f[k],device='cuda',dtype=torch.float64);tr=lambda m:m/m.diagonal(dim1=-1,dim2=-2).sum(-1)[...,None,None];ev=torch.linalg.eigh(tr(g('kk'))+tr(g('qq')))[1].flip(-1);qr=torch.einsum('jhim,jhik,jhkm->jhm',ev,g('qq'),ev);WG=((qr/qr.log().mean(-1,keepdim=True).exp())**SL).clamp(.417,4.07).float();EV=ev.float();wq=torch.tensor(np.stack([[[W.index(int(x)) for x in l] for l in PL[n][0]] for n in PL]),device='cuda')
def mix(j,r):
    # [32, K, K]: row i < r of the store = mixed coordinate i of the kept space
    n=torch.arange(K,device='cuda',dtype=torch.float64);r=torch.tensor(np.asarray(r),device='cuda',dtype=torch.float64)[:,None,None];i,m=n[None,:,None],n[None,None,:];D=torch.cos(np.pi*(2*m+1)*i/(2*r))*torch.sqrt(2/r)*torch.where(i==0,.5**.5,1.)*(i<r)*(m<r)
    s=torch.tensor(np.random.default_rng(j).choice([-1.,1.],(32,1,K)),device='cuda');M=(D*s)@ev[j].transpose(1,2);w=((M@g_qq[j])*M).sum(-1);y=torch.where(w>0,w.clamp_min(1e-300).log(),0.);gm=(y.sum(-1,keepdim=True)/r[:,:,0]).exp();return M.float(),torch.where(w>0,((w/gm).clamp_min(1e-300)**SL).clamp(.417,4.07),1.).float()
g_qq=g('qq')
def scan(q,k,v,g,be,S,j):
    T=len(q);n=NQ*32;E=torch.eye(K,device='cuda').repeat(32,1,1);TT=[];w_=[];u_=[];c0=C.const.rows(j,torch.arange(32,device='cuda'))
    for nm,(b,r,rot) in PL.items():
        if rot: M_,wm=mix(j,r[j]);TT.append(M_);w_.append(wm);u_.append(M_@c0['U'])      # rows past the rank are zero: nothing stored there
        else: TT.append(E);w_.append(c0['w']);u_.append(c0['U'])
    TT=torch.cat(TT);c=Q.sel(C.const.rows(j,torch.arange(32,device='cuda').repeat(NQ)),W);cc=(torch.cat(w_),c['psi'],torch.cat(u_),c['h'].to(S.dtype),c['a']);t0=C.tt[:1].repeat_interleave(n);ix=slice(32,32+n);s0=TT@S[ix];M=narrow(s0,dict(c,w=cc[0]),t0-1);P=torch.zeros(n,8,K,device='cuda');U=P.clone();sel=wq[:,j].reshape(-1);ar=torch.arange(n,device='cuda');zz=torch.zeros(n,V,device='cuda');o=torch.empty_like(v);S=S[:32].clone()
    for t in range(T):
        S=adv(S,k[t,:32],v[t,:32],g[t,:32],be[t,:32]);o[t,:32]=vm(q[t,:32],S)
        kk,vv,gg,bb,qq=mv(TT,k[t,ix]),v[t,ix],g[t,ix],be[t,ix],mv(TT,q[t,ix])
        _,oo,alt,e0,dl,G_,Cc,U5,AE,Qe,P,U=pre(M,P,U,s0,qq,kk,vv,gg,bb,zz,t0+t,*cc);M=torch.where(rsr(e0,dl,G_,Cc,U5),alt,oo).view(len(W),n,K,V);D_=M[sel,ar];o[t,ix]=vm(qq,D_)+vm(mv(P,qq),U)
    return o
class ScanW: apply=staticmethod(scan)
A=rows('r104_0,r104_1','E')[LO:HI];SS[:]=[4224];m=install();C.const=Q.Const();res=[];rid=[]
for x in A:
    prefix(m,[x]);assert len(C.rows)==1;C.rows=C.rows*NR;rp=lambda y,d:y.repeat_interleave(NR,d);C.first,C.tt=rp(C.first,0),rp(C.tt,0);C.pS={j:y.repeat(NR,1,1) for j,y in C.pS.items()};C.ptail={j:rp(y,0) for j,y in C.ptail.items()};C.past={l:[rp(y,1) for y in p] for l,p in C.past.items()};C.sg={};t1=time.time();s=C.rows[0][1];I=torch.tensor(ids(x)[s:s+HOR],device='cuda').repeat(NR,1);C.mode='win';m.eval()
    with torch.no_grad():
        y=m.model(inputs_embeds=m.model.embed_tokens(I),position_ids=(s+torch.arange(HOR,device='cuda')).repeat(NR,1),use_cache=False).last_hidden_state;o=[]
        for a in range(0,HOR,64): l=torch.log_softmax(m.lm_head(y[:,a:a+64]).float(),-1);o.append((l[:1].exp()*(l[:1]-l)).sum(-1))
    k=torch.cat(o,1).cpu().numpy();res.append(k);rid.append(x['rid']);print(x['rid'],f'{time.time()-t1:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB KL m nats a token',{n:round(1e3*float(v),2) for n,v in zip(ROW,k.mean(1))},flush=True);np.savez(OUT,kl=np.stack(res),rows=ROW,rids=rid)
print('ok281')
