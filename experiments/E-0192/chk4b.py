"""chk4b.py: heads whose residual b or c exceeds +0.3 with each set of constants, by width; share of heads"""
import sys,numpy as np,torch,os
R='/SSD/actquant_rloop/work/rloop/experiments/E-0191/'; A='/SSD/actquant_rloop/'; N=sys.argv[1:]; sys.argv=['x']; sys.path.insert(0,R+'code'); import mkcmp
F=dict(HX1017=A+'E-0183/plans/HX1017.pt',DB7=A+'E-0189/plans/DB7.pt',W5S=A+'E-0190/plans/W5S.pt')
for n in N:
    f=R+f'calls/law_out/{n}.jsonl.gain.npz'
    if not os.path.exists(f): print(n,'no law yet'); continue
    P=torch.load(F[n.split('_')[0]],map_location='cpu',weights_only=False)['plan']; w=np.array([[int(x) for x in P[k][0]] for k in sorted(P)]); m,ok=mkcmp.fit(np.load(f)['gram'].astype(float).sum(0))
    for q in (2,3,4,6,8):
        i=(w==q)&ok
        if i.sum()>=5: b,c=m[i][:,1],m[i][:,2]; print(n,q,'bit n',int(i.sum()),'mean b c',b.mean().round(3),c.mean().round(3),'median',np.median(b).round(3),np.median(c).round(3),'b > .3:',int((b>.3).sum()),'c > .3:',int((c>.3).sum()),'max b',b.max().round(2))
    j=np.argwhere((m[...,1]>.3)&ok&(w==2)); print('   2-bit heads b > .3 by layer',{int(l):int((j[:,0]==l).sum()) for l in np.unique(j[:,0])})
