"""mk51.py (dry|go): step 51, plan A for the answer: least loss of old content. Cost of head i at width w = 1 - exp(a(i,w) * mem(i)) where the measured uniform-map law a < 0 (share of what the head would still hold after its own native memory length that the rounding has erased), 0 where a >= 0; damage (Eq. 8) <= 1.5 x least, bytes <= 6,998,368. No accuracy, nothing from HX1017 (its file is only the container of the plan format)"""
import numpy as np,torch,sys,copy
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import csr_matrix,lil_matrix
R='/SSD/actquant_rloop/';W=R+'work/rloop/experiments/';C=R+'E-0191/out/coef/';BW=[2,3,4,6,8];bw=np.array(BW);CAP=6998368;z=np.load(W+'E-0128/results/p52/calib152.npz');c=z['cost'].astype(float);co={int(w):i for i,w in enumerate(z['widths'])};mem=np.load(C+'RES16.npz')['mem'].ravel();a=np.stack([np.load(C+f'U{w}_lin.npz')['a'].ravel() for w in BW],1).astype(float);b=np.stack([np.load(C+f'U{w}_lin.npz')['b'].ravel() for w in BW],1).astype(float)
print('mem finite',np.isfinite(mem).all(),'percentiles',np.percentile(mem,(10,50,90,100)).round(1).tolist(),'sum a by width',a.sum(0).round(2).tolist());L=1-np.exp(np.minimum(a,0)*np.minimum(mem,16384)[:,None]);dm=np.stack([c[:,co[w]] for w in BW],1);N=768*5
src=open(W+'E-0156/code/mkplans156.py').read();ns=dict(np=np);exec(src[src.index('D = 128'):src.index('cal, stepf')],ns);by=ns['by'];u=np.array([(by(np.full(768,q))-by(np.full(768,2)))/768 for q in BW]);b0=by(np.full(768,2));M=lil_matrix((768,N))
for i in range(768): M[i,5*i:5*i+5]=1
M=M.tocsr();by_=np.tile(u,768)
def solve(obj,cap=None):
    K=[LinearConstraint(M,1,1),LinearConstraint(csr_matrix(by_[None]),0,CAP-b0)]+([LinearConstraint(csr_matrix(dm.reshape(1,-1)),0,cap)] if cap else []);s=milp(obj.ravel(),constraints=K,integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=40,mip_rel_gap=1e-4));assert s.x is not None,s.message;return s.x.reshape(768,5).argmax(1)
at=lambda A,j:A[np.arange(768),j].sum();d0=at(dm,solve(dm));jA=solve(L,1.5*d0)
def wd(f): p=torch.load(R+f,weights_only=False,map_location='cpu')['plan'];return np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
P={'A1':bw[jA],**{k:wd(f'E-0194/{k}.pt') for k in('F1','F0','C9','D9','F1R')},'HX1017':wd('E-0183/plans/HX1017.pt'),'DB7':wd('E-0189/plans/DB7.pt'),'W5S':wd('E-0190/plans/W5S.pt')};lay=np.arange(768)//32
for n,w in P.items():
    j=np.searchsorted(bw,w);l=L[np.arange(768),j];print(f'{n:7} loss of old content {l.sum():6.1f}, heads of memory > 40 {l[mem>40].sum():6.1f}, layers 10-17 {l[(mem>40)&(lay>=10)&(lay<18)].sum():5.1f} | damage {at(dm,j):.2f} (least {d0:.2f}) bytes {by(w)}',dict(zip(*[q.tolist() for q in np.unique(w,return_counts=True)])),'heads other than F1',int((w!=P['F1']).sum()))
if sys.argv[1]=='go':
    tm=torch.load(R+'E-0183/plans/HX1017.pt',weights_only=False,map_location='cpu');[tm['plan'][k][0].copy_(torch.as_tensor(P['A1'][32*l:32*l+32]).to(tm['plan'][k][0].dtype)) for l,k in enumerate(sorted(tm['plan']))];torch.save(tm,R+'E-0194/A1.pt');print('saved A1')
