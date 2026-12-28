"""ref211.py (step 211): ref210.py's torch reference of a write (ref207.py's) whose 2-bit heads round to the plain nearest level. ND [n] or bool: heads WITHOUT the dither; the others keep the quad dither (arm X). 3 bit and above: nearest, as in X
Tie y = -2: to -1, as the codec with d = 0 (kern211.py); conversions can meet it, their input lies on a grid. Same error either way"""
import torch,ref210 as Q
R=Q.R;RD=Q.RD;ND=[True];Q.M3[0]=False
def grid(bits,t,psi):
    """-> dithered 2-bit mask, nearest 2-bit mask, q, u, phase (0 without a dither)"""
    two=(bits==2)[:,None,None];n=torch.as_tensor(ND[0],device=bits.device)
    if n.dim(): n=n[:,None,None]
    return two&~n,two&n,*RD.levels(bits),R.RP.quad(t,psi)*(two&~n)
def level(X,rf,c,g):
    dit,near,q,u,d=g;sp=rf*c;y=torch.where(sp!=0,X/sp,torch.zeros_like(X));return torch.where(dit,R.DL.z_sub(X,sp,d),torch.where(near,torch.where(y>=0,1.,-1.)*torch.where((y>=2)|(y<-2),3.,1.),torch.round(X/rf/c).maximum(-q).minimum(q)))
Q.grid,Q.level=grid,level;once,encode=Q.once,Q.encode      # ref210's texts, read these two
