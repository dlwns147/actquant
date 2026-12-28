"""ref210.py (step 210): ref207.py's torch reference of a write (read, not edited) whose encode knows the dither at 3 bit. M3 [n] or bool: 3-bit heads that have it. One formula for all: decode sp clamp(z - u d, +-q), u = 2 at 2 bit, 1 above, d = 0 where there is no dither"""
import torch,ref207 as R
M3=[True];RD=R.RD
def grid(bits,t,psi):
    """-> 2-bit mask, 3-bit dither mask, q, u, phase (0 without a dither)"""
    two=(bits==2)[:,None,None];three=((bits==3)&torch.as_tensor(M3[0],device=bits.device))[:,None,None];return two,three,*RD.levels(bits),R.RP.quad(t,psi)*(two|three)
def level(X,rf,c,g):
    two,three,q,u,d=g;sp=rf*c;y=torch.where(sp!=0,X/sp,torch.zeros_like(X));return torch.where(two,R.DL.z_sub(X,sp,d),torch.where(three,torch.round(y+d).clamp(-3,3),torch.round(X/rf/c).maximum(-q).minimum(q)))
dec=lambda z,sp,g:torch.where(g[0]|g[1],sp*(z-g[3]*g[4]).maximum(-g[2]).minimum(g[2]),sp*z)
def once(cod,T,bits,w,t,psi):
    """one encode with nothing around it (a conversion) -> decoded"""
    _,_,rf,c=cod.q(T,bits,w,t,psi);g=grid(bits,t,psi);return dec(level(T.float(),rf,c,g),rf*c,g)
def encode(cod,T,M0,k,g_,be,bits,w,t,psi,h,U,kap=.5,tau=.05,lam=32.):
    """= ref207.encode (correction, clip, brake, RSR) -> decoded as stored, brake hit"""
    _,_,rf,c=cod.q(T,bits,w,t,psi);g=grid(bits,t,psi);sp=rf*c;q,u=g[2],g[3];cap=u*kap*sp.abs();z0=level(T,rf,c,g);X=T+R.correction(T,M0,k,g_,be,h).maximum(-cap).minimum(cap);z=torch.where(X==T,z0,level(X,rf,c,g))
    hit=(dec(z,sp,g)*T).sum((1,2))>(1+tau)*(T*T).sum((1,2));i=hit[:,None,None];X=torch.where(i,T,X).float();z=torch.where(i,z0,z);D=dec(z,sp,g).float()
    e0=D-X;za=z+u*torch.where((e0<0)==(sp>0),1.,-1.);ok=(za.abs()<=q)&(sp!=0)&(e0!=0);alt=dec(za,sp,g);fl=R.R9.rsr(e0,alt-X,ok,U,torch.full((len(T),),lam,device=T.device));return torch.where(fl,alt,D),hit
R.encode=encode
