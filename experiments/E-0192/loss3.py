"""VOID (log.md 12-24): step taken from the error energy, circular. loss3.py: step 3 pre-check (log.md): lost share of an update predicted from change size / step, no fitted constant, against the measured law"""
import sys,numpy as np,torch
R='/SSD/actquant_rloop/work/rloop/experiments/E-0191/'; A='/SSD/actquant_rloop/'; sys.argv=['x']; sys.path.insert(0,R+'code'); import mkcmp
F=dict(W5S=A+'E-0190/plans/W5S.pt',HX1017=A+'E-0183/plans/HX1017.pt',DB7=A+'E-0189/plans/DB7.pt'); J=np.arange(-4000,4000)+.5
def L(x): return 1-sum(np.exp(-(j*x)**2/2) for j in J[(abs(J)<400)])*x/np.sqrt(2*np.pi)   # x = s / sigma
rk=lambda v:np.argsort(np.argsort(v)); 
for p,f in F.items():
    P=torch.load(f,map_location='cpu',weights_only=False)['plan']; w=np.array([[int(x) for x in P[k][0]] for k in sorted(P)]); G=np.load(A+f'E-0191/out/rep/vsp_{p}.jsonl.gain.npz')['gram'].astype(float).sum(0); m,ok=mkcmp.fit(G)
    d,e,x=G[...,1,1],G[...,2,2],G[...,1,2]; u=np.maximum(d+e+2*x,1e-300); r=np.stack([G[...,i,3] for i in range(3)],-1); co=m; ne=G[...,3,3]-np.einsum('...i,...ij,...j',co,G[...,:3,:3],co)
    s=np.sqrt(np.maximum(12*ne,1e-300)); xx=s/np.sqrt(u); pr=-L(np.clip(xx,.05,60)); me=(co[...,1]*(d+x)+co[...,2]*(e+x))/u
    for q in (2,3,4,6):
        i=(w==q)&ok; a,b=pr[i],me[i]; print(p,q,'bit n',int(i.sum()),'step / rms change pct 10 50 90',np.percentile(xx[i],(10,50,90)).round(1),'| lost, predicted median',np.median(a).round(3),'measured',np.median(b).round(3),'| median |error|',np.median(abs(a-b)).round(3),'rank r',np.corrcoef(rk(a),rk(b))[0,1].round(3))
