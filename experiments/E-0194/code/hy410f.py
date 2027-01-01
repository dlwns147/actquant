"""hy410f.py (step 410 f): is the lasting value direction of step 410 d only ONE LOUD VALUE CHANNEL (the codec has a scale a column, so a loud column has the coarse grid and carries |R|^2)? hy410.py imported, only looks, arm P/1. usage replay SPEC
by width, at writes, mean over heads x tokens of the head's own ratio:
 top1, top4   share of |R|^2 in the head's loudest 1, 4 value columns (by |X column|^2)     x1  share of |X|^2 in the loudest one
 new, eight   share of |R|^2 caught by the newest / all eight right vectors
 wnew, weight the same after every column of R and u is divided by the rms of X's column (error relative to its channel); white 1/128 = .008, 8/128 = .0625
READING (frozen before output): top1 >= .5 x new and wnew <= .05 = the correction repairs one loud channel and there is nothing general to catch: the idea ends with this cause; wnew >= .15 = a real lasting direction beside the scales, then the same correction in the channel-relative metric is the next arm"""
import sys,torch,numpy as np
import hy410 as Z
CX={};AC={};ec,cc,nc=Z.each,Z.corr,Z.note
def each(*a): o=ec(*a);CX['X']=o[4];return o
def cap(R,U):
    Y=U@R.transpose(-1,-2);r=(R*R).sum((-2,-1)).clamp_min(1e-30);u=(U*U).sum(-1).clamp_min(1e-30);return (Y[:,:,7]**2).sum(-1)/u[:,:,7]/r,(Y*Z.ls(U@U.transpose(-1,-2),Y)).sum((-2,-1))/r
def corr(R,L,P,U,kd):
    X=CX.pop('X',None)
    if X is not None:
        x2=(X*X).mean(-2);r2=(R*R).sum(-2);t=r2.sum(-1).clamp_min(1e-30);i=x2.topk(4,-1).indices;g=r2.gather(-1,i);d=x2.sqrt();d=d.clamp_min(1e-4*d.amax(-1,keepdim=True)).clamp_min(1e-20);a=cap(R,U);b=cap(R/d[...,None,:],U/d[...,None,:])
        CX['y']=torch.stack([g[...,0]/t,g.sum(-1)/t,x2.amax(-1)/x2.sum(-1).clamp_min(1e-30),*a,*b,torch.ones_like(t)],-1).double()
    return cc(R,L,P,U,kd)
def note(G,i,st,wd,where,hs=None):
    y=CX.pop('y',None)
    if y is not None: AC.setdefault('w',torch.zeros(len(G.names),5,8,device=y.device,dtype=torch.float64)).index_add_(1,wd,torch.nan_to_num(y))
    nc(G,i,st,wd,where)
Z.each=each;Z.corr=corr;Z.note=note;Z.EACH[0]=each
if __name__=='__main__':
    Z.X7.replay(sys.argv[2]);a=AC['w'].cpu().numpy()
    for j,w in enumerate((8,6,4,3,2)): print(f'[hy410f] {w} bit P/1',{n:round(float(a[0,j,m]/a[0,j,7]),4) for m,n in enumerate(('top1','top4','x1','new','eight','wnew','weight'))},'n',int(a[0,j,7]),flush=True)
    print('[hy410] DONE',flush=True)
