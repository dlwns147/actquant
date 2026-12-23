"""lawtab.py: step 1 table. per width: mean a, b, c deployed -> with the constants; heads with a > .001; cut of signed / absolute sums"""
import sys,os,numpy as np,torch
X='/SSD/actquant_rloop/work/rloop/experiments/E-0191/'; A='/SSD/actquant_rloop/'; N=sys.argv[1:]; sys.argv=['x']; sys.path.insert(0,X+'code'); import mkcmp
PF=dict(HX1017=A+'E-0183/plans/HX1017.pt',DB7=A+'E-0189/plans/DB7.pt',W5S=A+'E-0190/plans/W5S.pt')
for n in N:
    f=X+f'calls/law_out/{n}.jsonl.gain.npz'
    if not os.path.exists(f): continue
    p=n.split('_')[0]; PL=torch.load(PF[p],map_location='cpu',weights_only=False)['plan']; b=np.array([[int(x) for x in PL[k][0]] for k in sorted(PL)]); z=np.load(f); L=np.load(A+f'E-0191/out/coef/{p}_lin.npz'); c=np.stack([L[x] for x in 'abc'],-1).astype(float); bad=((c<=np.array([-.5,-1,-1]))|(c>=np.array([.02,.5,.5]))).any(-1)
    w,o0=mkcmp.fit(np.load(A+f'E-0191/out/rep/vsp_{p}.jsonl.gain.npz')['gram'].astype(float).sum(0)); m,o1=mkcmp.fit(z['gram'].astype(float).sum(0)); ok=o0&o1&~bad; print(n,'heads used',int(ok.sum()),'left out',[(int(l),int(h)) for l,h in zip(*np.where(~ok))])
    print('==',n,'signed',w[ok].sum(0).round(1),'->',m[ok].sum(0).round(1),'absolute',np.abs(w[ok]).sum(0).round(1),'->',np.abs(m[ok]).sum(0).round(1),'| a>.001 heads',int((w[ok][:,0]>.001).sum()),'->',int((m[ok][:,0]>.001).sum()),'max a',m[ok][:,0].max().round(4)); G0=np.load(A+f'E-0191/out/rep/vsp_{p}.jsonl.gain.npz')['gram'].astype(float).sum(0); G1=z['gram'].astype(float).sum(0); r=lambda G:G[...,3,3][ok]/G[...,0,0][ok]; print('   write error energy / matrix energy, median head',np.median(r(G0)).round(5),'->',np.median(r(G1)).round(5))
    for q in (2,3,4,6,8):
        i=(b==q)&ok
        if i.any(): print('  ',q,'bit',int(i.sum()),w[i].mean(0).round(4),'->',m[i].mean(0).round(4))
