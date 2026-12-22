"""fixpiv189.py: is the FP16 contrast an optimizer artefact? Byte-aware one-stage DP over the other 736 heads with a plan's 32 FP16 heads fixed, menu +3, vs the nominal-bit two-stage plan; and a pivot-free nominal-bit DP."""
import numpy as np
src=open('experiments/E-0156/code/mkplans156.py').read(); ns=dict(np=np); exec(src[src.index('D = 128'):src.index('cal, stepf')],ns); dp,by,hb,hist,FIX=[ns[k] for k in ('dp','by','hb','hist','FIX')]
Z=np.load('experiments/E-0128/results/p52/calib152.npz'); W=[int(x) for x in Z['widths']]; c=Z['cost'].astype(float); col={w:i for i,w in enumerate(W)}; n=768; CAP=6998368
L=lambda s: np.load(f'experiments/E-0189/code/bits_{s}.npy').astype(int); eq=lambda b: float(sum(c[h,col[int(b[h])]] for h in range(n)))
def bdp(piv,menu):
    rest=np.setdiff1d(np.arange(n),piv); u=np.array([hb(w)//128 for w in menu]); B=(CAP-FIX-len(piv)*hb(16))//128; b=np.zeros(n,int); b[piv]=16
    for dec in range(200):
        b[rest]=np.array(menu)[dp(c[rest][:,[col[w] for w in menu]],u,B-dec)]
        if by(b)<=CAP: return b
g,g3=L('G7'),L('G7M3'); p,p3=np.where(g==16)[0],np.where(g3==16)[0]; print('shared pivots',len(set(p)&set(p3)))
for nm,ref,piv,menu in (('G7 pivots, menu4',g,p,[2,4,6,8]),('G7 pivots, menu+3',g,p,[2,3,4,6,8]),('G7M3 pivots, menu+3',g3,p3,[2,3,4,6,8])):
    b=bdp(piv,menu)
    if nm=='G7 pivots, menu+3': np.save('experiments/E-0189/code/bits_F3.npy',b)
    print(nm,'byte DP',by(b),hist(b),'eq8',round(eq(b),3),'| plan eq8',round(eq(ref),3),'heads differ',int((b!=ref).sum()))
best=None
for B in range(1600,2600):
    b=np.array([2,3,4,6,8])[dp(c[:,[col[w] for w in (2,3,4,6,8)]],[2,3,4,6,8],B)]
    if by(b)<=CAP: best=(B,b)
    else: break
b=best[1]; print('no pivots, nominal-bit DP',by(b),hist(b),'eq8',round(eq(b),3),'vs DB7 heads differ',int((b!=L('DB7')).sum()))
