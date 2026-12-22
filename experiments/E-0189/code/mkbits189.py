# E-0189: GGA+PW rule (32 fp16 pivots by stage-1 risk, two-stage nominal-bit DP on Eq. 8 costs) with 3 added to the menu, at the 7 MB cap; first rebuilds G7 with the published menu (0 heads differ). Run from the project root.
import numpy as np, re, time
src=open('experiments/E-0156/code/mkplans156.py').read()
g={}; exec(src[src.index('D = 128'):src.index('cal, stepf')],dict(np=np),g)
ns=dict(np=np); exec(src[src.index('D = 128'):src.index('cal, stepf')],ns); dp,by,hist=ns['dp'],ns['by'],ns['hist']
Z=np.load('experiments/E-0128/results/p52/calib152.npz'); W=[int(x) for x in Z['widths']]; c=Z['cost'].astype(float); col={w:i for i,w in enumerate(W)}; n=768; CAP=6998368
def gga(menu,unit,cap,lo,P=32):
    cm=c[:,[col[w] for w in menu]]; u=[w//unit for w in menu]; best=None
    for B in range(lo,8*n//unit):
        j=dp(cm,u,B); risk=cm[np.arange(n),j]; piv=np.argsort(-risk,kind='stable')[:P]; rest=np.setdiff1d(np.arange(n),piv)
        R=B-8*P//unit
        if R*unit<2*len(rest): continue
        j2=dp(cm[rest],u,R); b=np.zeros(n,int); b[piv]=16; b[rest]=[menu[x] for x in j2]
        if by(b)<=cap: best=(B,b)
        else: break
    return best
def eq(b): return sum(c[h,col[int(b[h])]] for h in range(n))
t=time.time()
G7=np.load('experiments/E-0168/results/lock/bits_G7_E0159.npy').astype(int)
a=gga([2,4,6,8],2,CAP,860); print('rebuild G7 diff',(a[1]!=G7).sum(),a[0],by(a[1]),time.time()-t)
b=gga([2,3,4,6,8],1,CAP,2*a[0]-60); g3=b[1]; print('G7+3',b[0],by(g3),hist(g3),'diff',(g3!=G7).sum(),time.time()-t, 'pivots same',(set(np.where(g3==16)[0])==set(np.where(G7==16)[0])))
DB=np.load('experiments/E-0168/results/lock/plans/DB7.npy').astype(int); M4=np.load('experiments/E-0156/plans/bits_EQ8DP_menu4_7MB.npy').astype(int)
for nm,x in (('G7',G7),('G7+3',g3),('DPmenu4',M4),('DB7',DB)): print(nm,by(x),hist(x),'eq8',round(float(eq(x)),4))
np.save('experiments/E-0189/code/bits_G7M3.npy',g3)
