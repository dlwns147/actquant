"""hy410d.py (p200): WHAT the rounding error of the matrix is made of. hy410.py imported, not edited; arms P/1, K/1. usage replay SPEC
Share of |R|^2 caught by one value vector, at a write and at a cut apart, by the width of the head at that token:
 evicted   the value vector of the write folded at this token (writes only)      newest   the newest waiting write
 past      the same head's own newest value vector 128 to 255 tokens earlier     other    the newest value vector of head h + 7 of the same layer
 swallowed share of |R|^2 on entries whose stored value did not move (|Q(X) - M before| < a quarter of a grid step of that row)     change  |X - M before|^2 / |R|^2
each once with energies summed over heads x tokens, once as the mean over heads x tokens of the head's own ratio
READING (frozen before output): newest - past <= .10 = a lasting value direction of the head, not the swallowed write; evicted - past >= .20 and swallowed >= .5 = swallowed writes; else mixed. White noise 1/128 = .008"""
import sys,torch,numpy as np
import hy410 as Z
CX={};AC={};HI={};ec,cc,nc=Z.each,Z.corr,Z.note
def each(M,P,U,*a):
    w=a[5];k=id(w);o=ec(M,P,U,*a);h=HI.setdefault(k,[0,None,None]);v=o[2][:,:,7]
    if h[0]%128==0: h[1],h[2]=h[2],v.clone()
    h[0]+=1;CX.update(ev=U[:,:,0],M0=M,past=h[1],Q=o[0],qm=a[7]);return o
def corr(R,L,P,U,kd):
    r=(R*R).sum((-2,-1)).clamp_min(1e-30);g=lambda u:((R*u[...,None,:]).sum(-1)**2).sum(-1)/(u*u).sum(-1).clamp_min(1e-30);n=U[:,:,7];c=dict(CX);CX.clear();z=torch.full_like(r,float('nan'));S=[z,g(n),z,g(n.roll(7,1)) if U.shape[1]==Z.H else z,z,z]
    if c:
        S[0]=g(c['ev']);S[2]=g(c['past']) if c['past'] is not None else z;st=c['Q'].abs().amax(-1,keepdim=True)/c['qm'];S[4]=(R*R*((c['Q']-c['M0']).abs()<.25*st)).sum((-2,-1));d=R+c['Q']-c['M0'];S[5]=(d*d).sum((-2,-1))
    CX['x']=torch.stack([r]+S,-1);return cc(R,L,P,U,kd)
def note(G,i,st,wd,where,hs=None):
    x=CX.pop('x').double();CX.clear();r=x[...,:1];f=torch.isfinite(x);y=torch.cat([torch.where(f,x,0.),torch.where(f,r,0.),torch.where(f,x/r,0.),f.double()],-1);AC.setdefault(where,torch.zeros(len(G.names),5,y.shape[-1],device=x.device,dtype=torch.float64)).index_add_(1,wd,y);nc(G,i,st,wd,where)
Z.each=each;Z.corr=corr;Z.note=note;Z.EACH[0]=each
if __name__=='__main__':
    Z.X7.replay(sys.argv[2]);N=['evicted','newest','past','other','swallowed','change']
    for k,d in AC.items():
        for i in range(d.shape[0]):
            for j,w in enumerate((8,6,4,3,2)):
                a=d[i,j].cpu().numpy().reshape(4,7)
                if a[3,0]: print(f'[hy410d] {k} row {i} {w} bit | summed',{n:round(float(a[0,m+1]/max(a[1,m+1],1e-30)),3) for m,n in enumerate(N) if a[3,m+1]},'| mean of heads',{n:round(float(a[2,m+1]/a[3,m+1]),3) for m,n in enumerate(N) if a[3,m+1]},'| n',int(a[3,0]),flush=True)
    print('[hy410] DONE',flush=True)
