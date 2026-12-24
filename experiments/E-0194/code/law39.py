"""law39.py plan NAME WIDTH | const NAME PASS: step 39b. plan: uniform-width plan file from HX1017.pt (pivots kept, they are the same in every plan). const: constants of the compensation, ah = 0, from the measured laws E-0194/law/NAME.jsonl.gain.npz (as deployed) and, for pass 2, NAMEp1 (with pass 1): mkcmp.command / second as for HX1017_u2 -> E-0191/out/coef/NAME{p1,u}_cmp.npz"""
import sys,os,copy,numpy as np
R='/SSD/actquant_rloop/';sys.path.insert(0,R+'work/rloop/experiments/E-0191/code');import mkcmp as K
if sys.argv[1]=='plan':
    import torch;P=torch.load(R+'E-0183/plans/HX1017.pt',weights_only=False,map_location='cpu');w=sys.argv[3]
    B=np.full((24,32),int(w)) if w.isdigit() else np.load(w);[P['plan'][k][0].copy_(torch.as_tensor(B[l]).to(P['plan'][k][0].dtype)) for l,k in enumerate(sorted(P['plan']))];torch.save(P,R+f'E-0194/{sys.argv[2]}.pt');print('plan',sys.argv[2],np.unique(B,return_counts=True))
else:
    n,p=sys.argv[2],int(sys.argv[3]);G=lambda x:np.load(R+f'E-0194/law/{x}.jsonl.gain.npz')['gram'].astype(float).sum(0);l0,o0=K.fit(G(n));l0=np.clip(l0,[-.5,-1,-1],[.02,.5,.5]);bad=((l0<=np.array([-.5,-1,-1]))|(l0>=np.array([.02,.5,.5]))).any(-1)|~o0;m=lambda l:l[~bad].mean(0).round(4).tolist()
    print(n,'deployed mean a b c',m(l0),'bad',int(bad.sum()))
    if p==1: h=np.stack(K.command(*np.moveaxis(l0,-1,0),soft=K.SOFT),-1)
    else:
        q=np.load(R+f'E-0191/out/coef/{n}p1_cmp.npz');h0=np.stack([q[x] for x in('ah','bh','ch')],-1);l1,o1=K.fit(G(n+'p1'));bad|=~o1;print(n,'pass 1 mean a b c',m(l1));h=np.stack(K.second([(np.zeros_like(h0),l0),(h0,l1)]),-1)
    h[...,0]=0;h[bad]=0;f=R+f'E-0191/out/coef/{n}{"p1" if p==1 else "u"}_cmp.npz';np.savez(f,ah=h[...,0],bh=h[...,1],ch=h[...,2],kap=K.KAP,tau=K.TAU,plan=n);print(f)
