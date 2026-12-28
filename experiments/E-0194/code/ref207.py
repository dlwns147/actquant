"""ref207.py (step 207): plain torch reference of one write of a state head with a queue of K entries, and of a step of (bits, K). Used by law207.py (constants) and test207.py (kernels, conversions). The write is cmp191.py's own reference (erase, correction, comp_ref: text read there, not edited), the deployed codec RD.CodecD, quad phase, R9.rsr with lam 32
  state   O [n, 128, 128] decoded matrix; P [n, 8, 128] left factors, Q [n, 8, 128] right factors, decoded FP8, filled from the right (slot 7 = newest), zero below slot ev = 8 - K; K [n]
  write   queue entries aged by this write's erase, re-stored in FP8; the entry of slot ev goes into the matrix (K = 0: the write itself, as fp8(beta k) fp8(v)'), one encode of T = erased matrix + it, then the new write enters slot 7 (K = 0: nothing is kept)
  read    S = O + sum P'Q over the valid slots"""
import os,sys,numpy as np,torch
R0='/SSD/actquant_rloop/work/rloop/experiments/';sys.path[:0]=[R0+x for x in('E-0187/code','E-0190/code','E-0190/codeq','E-0191/code')]
_a=sys.argv;sys.argv=[_a[0]]
import replay187 as RP,replay187d as RD,replay190 as R9,dithlib170 as DL,mkcmp as MK
sys.argv=_a
_s=open(R0+'E-0191/code/cmp191.py').read();_i=_s.index('# ---------------------------------------------------------------- torch reference');_j=_s.index('# ---------------------------------------------------------------- tests');C={'np':np,'torch':torch,'KAP':.5,'TAU':.05};exec(_s[_i:_j],C)
erase,correction,comp_ref,fitlaw,gram=(C[k] for k in('erase','correction','comp_ref','fitlaw','gram'));fp8=RP.fp8_rows
def encode(cod,T,M0,k,g,be,bits,w,t,psi,h,U,kap=.5,tau=.05,lam=32.):
    """-> decoded matrix as stored, guard hit"""
    _,z0,rf,c=cod.q(T,bits,w,t,psi);two=(bits==2)[:,None,None];ph=RP.quad(t,psi)*two
    X,z,dec,hit=comp_ref(T,correction(T,M0,k,g,be,h),z0,rf,c,bits,ph,kap,tau);X,dec=X.float(),dec.float()
    qm,u=RD.levels(bits);sp=rf*c;e0=dec-X;za=z+u*torch.where((e0<0)==(sp>0),1.,-1.);ok=(za.abs()<=qm)&(sp!=0)&(e0!=0);alt=torch.where(two,DL.dec_mode(1,sp,za,ph),sp*za);fl=R9.rsr(e0,alt-X,ok,U,torch.full((len(T),),lam,device=T.device));return torch.where(fl,alt,dec),hit
def leave(P,Q,K,k,v,g,be):
    """-> aged P, (left, right) factor of the entry that goes into the matrix"""
    n=torch.arange(len(P),device=P.device);bk=be[:,None]*k;Rv=fp8(g[:,None,None]*(P-bk[:,None]*(k[:,None]*P).sum(-1,keepdim=True)));ev=(8-K).clamp(max=7).long();z=(K==0)[:,None];return Rv,torch.where(z,fp8(bk),Rv[n,ev]),torch.where(z,fp8(v),Q[n,ev])
def push(Rv,Q,K,k,v,be):
    P=torch.cat([Rv[:,1:],fp8(be[:,None]*k)[:,None]],1);Q=torch.cat([Q[:,1:],fp8(v)[:,None]],1);m=(torch.arange(8,device=Q.device)[None]>=8-K[:,None])[...,None];return P*m,Q*m
def write(cod,O,P,Q,K,k,v,g,be,bits,w,t,psi,h,U,**kw):
    """-> O', P', Q', erased matrix, entry [n, 128, 128], T, guard hit"""
    A=erase(O,k,g,be);Rv,a,b=leave(P,Q,K,k,v,g,be);E=a[:,:,None]*b[:,None];T=A+E;On,hit=encode(cod,T,O,k,g,be,bits,w,t,psi,h,U,**kw);P,Q=push(Rv,Q,K,k,v,be);return On,P,Q,A,E,T,hit
def lower(O,P,Q,K1):
    """the matrix before the ONE encode of a step to K1 [n]: the entries that have no room any more added, oldest first; and the queue left"""
    m=torch.arange(8,device=O.device)[None]<8-K1[:,None];X=O
    for i in range(8): X=X+(P[:,i]*m[:,i,None])[:,:,None]*Q[:,i][:,None]
    return X,P*~m[...,None],Q*~m[...,None]
read=lambda O,P,Q:O+torch.einsum('nmk,nmv->nkv',P,Q)
