"""price287.py (step 287, from price277.py, text copied): first-order price of keeping r = 112 96 80 64 48 KEY ROWS of a state head, no rounding, measured directly (no ratio to X's width price, which step 286 refuted): effect on the text's log-prob = sum over reads of do . (o' - o), do = adjoint at the head's output, 2,048 tokens after the cut
 row orders  en  energy, query x state (rk285.npz, the engine's)      ef  mean squared effect of a coordinate (co2 of step 277's fit, texts 0:16; gradient, no label)
 texts 16:32 only: both orders are fitted on 0:16. OUT287=file.npz + price271f.py's arguments and environment (STATE=1)"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);t=open(os.path.join(HERE,'price271f.py')).read();a="if __name__=='__main__':\n    if A_[0]=='bench'";assert t.count(a)==1;exec(compile(t[:t.index(a)],'price271f(277)','exec'),globals())
import numpy as np
ScanW=ScanF;MODE='B';OUTF=os.environ['OUT287'];RK=(112,96,80,64,48);BN=('en','ef');REC={};FIT={}
if MODE=='B':
    rk=torch.tensor(np.load(os.path.join(HERE,'rk285.npz'))['rk'].astype(np.int64),device='cuda');ef=torch.tensor(np.load('out/f/p277_fit.npz')['co2'],device='cuda').argsort(-1,descending=True).argsort(-1)
    FIT=torch.stack([torch.diag_embed((o<r).float()) for o in(rk,ef) for r in RK],1)     # [24, 10, 32, 128, 128]
def price_state(j,q,k,v,g,be,S,do,Lw):
    assert len(S)==32;T=len(q);o0=torch.zeros(32,dtype=torch.float64,device=S.device);R=REC.setdefault(j,{})
    if MODE=='A':
        m=dict(kk=torch.einsum('tni,tnj->nij',k,k),qq=torch.einsum('tni,tnj->nij',q,q),ss=torch.zeros(32,K,K,device=S.device));co=torch.zeros(32,K,device=S.device,dtype=torch.float64)
        for t in range(T):
            S=adv(S,k[t],v[t],g[t],be[t]);co+=(q[t]*mv(S,do[t])).double()
            if t%64==63: m['ss']+=S@S.transpose(1,2)
        for a,b in m.items(): R[a]=R.get(a,0)+b.double().cpu().numpy()
        R.setdefault('co',[]).append(co.cpu().numpy());return
    P=FIT[j];n=P.shape[0];w=lambda y:y[None].expand(n,*y.shape).reshape(n*32,*y.shape[1:]);P=P.reshape(-1,K,K);Sp=P@w(S);s=torch.zeros(n,32,dtype=torch.float64,device=S.device);en=s.clone();e0=o0.clone();x0=o0.clone()
    for t in range(T):
        S=adv(S,k[t],v[t],g[t],be[t]);o=vm(q[t],S);Sp=adv(Sp,mv(P,w(k[t])),w(v[t]),w(g[t]),w(be[t]));d=vm(w(q[t]),Sp).view(n,32,-1)-o
        s+=(d*do[t]).sum(-1,dtype=torch.float64);en+=d.square().sum(-1,dtype=torch.float64);e0+=o.square().sum(-1,dtype=torch.float64);x0-=(o*do[t]).sum(-1,dtype=torch.float64)
    R.setdefault('s',[]).append(s.cpu().numpy());R.setdefault('en',[]).append((en/e0).cpu().numpy());R.setdefault('r0',[]).append(x0.cpu().numpy())
main();js=sorted(REC);assert js==list(range(24));o={}
for a in REC[0]: o[a]=np.stack([np.stack(REC[j][a]) if isinstance(REC[j][a],list) else REC[j][a] for j in js])
np.savez(OUTF,**o,ranks=RK,bases=BN);print('ok287')
