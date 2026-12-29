"""price277.py (step 277, screen for Gemini's i6 idea, prior k81): first-order price of keeping only r of a state head's 128 key-side dimensions, no rounding (a lower limit for r with 2 bit beside it).
 state S [K, V], read q'S. Kept space Pi: at the cut S > Pi S, later writes with Pi k (closed loop). Effect on the text's log-prob = sum over reads of do . (o' - o), do = adjoint at the head's output (exact run, KV 4 bit), as S1r of price103 for widths.
 mode A  (texts 0:16)  moments kk', qq', SS' and the signed effect of every key coordinate; removal (r 0)
 mode B  (texts 16:32) prices of r 96, 64, 32 with the bases fitted on A: kq (kk' + qq', each over its trace), st (SS', SPARE), co (coordinates with the largest mean squared effect; needs no basis matrix); removal
usage  M277=A|B OUT277=file.npz [IN277=fit.npz] + price271f.py's arguments and environment (STATE=1 there to reach price_state)"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);t=open(os.path.join(HERE,'price271f.py')).read();a="if __name__=='__main__':\n    if A_[0]=='bench'";assert t.count(a)==1;exec(compile(t[:t.index(a)],'price271f(277)','exec'),globals())
import numpy as np
ScanW=ScanF;MODE=os.environ['M277'];OUTF=os.environ['OUT277'];RK=(96,64,32);BN=('kq','st','co');REC={};FIT={}
if MODE=='B':
    z=np.load(os.environ['IN277']);g=lambda k:torch.tensor(z[k],device='cuda',dtype=torch.float64);tr=lambda m:m/m.diagonal(dim1=-1,dim2=-2).sum(-1)[...,None,None]
    ev=dict(kq=torch.linalg.eigh(tr(g('kk'))+tr(g('qq')))[1].flip(-1),st=torch.linalg.eigh(g('ss'))[1].flip(-1));od=g('co2').argsort(-1,descending=True)
    ev['co']=torch.zeros_like(ev['kq']).scatter_(2,od[:,:,None,:],1.)          # column c = unit vector of the c-th best coordinate
    FIT=torch.stack([ev[b][...,:r]@ev[b][...,:r].transpose(-1,-2) for b in BN for r in RK],1).float()     # [24, 9, 32, 128, 128]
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
np.savez(OUTF,**o,ranks=RK,bases=BN);print('ok277')
