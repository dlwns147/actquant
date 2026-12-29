"""snr264.py (host, no GPU): step 264, can the score of c179 (Cov over free texts of 'ends by the deadline' with the first-order log-likelihood change of a head's cut) be ESTIMATED a head? Our price st[h, w] = half the mean squared log-likelihood change a token, so over T tokens Var(L_h) = 2 T st. Noise of the covariance with N texts = sd(F) sd(L_h) / sqrt(N), F a yes / no of rate .58. Signal = the measured gain (XG - XN, 14.8 points) shared by the 162 heads. Cauchy-Schwarz: no first-order effect can exceed sd(F) sd(L)
Rule written before the numbers: per-head signal to noise under 1 at N = 400 = the score as proposed cannot rank heads; sets are then the only thing it can price"""
import numpy as np,sched179 as S
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/'
x,_=S.load(S.O+'p179h_k1');st,_=S.prices(x,np.arange(32));W0=np.load(A+'sets220.npz')['slow162'].astype(int);M=np.load(A+'set263.npy');T=9000;sF=np.sqrt(.58*.42)
for w in(6,4,3,2):
    i=S.W.index(w);v=2*T*st[:,i];s=np.sqrt(v[W0]);e=.148/162
    # whole set: heads' changes add up independently (lower) or fully together (upper)
    lo,up=np.sqrt(v[W0].sum()),s.sum()
    print(f'{w} bit: sd of L a head, median {np.median(s):.4f} [{np.percentile(s,10):.4f}, {np.percentile(s,90):.4f}]; set {lo:.2f} to {up:.2f}; signal / noise a head at 400 texts {e/(sF*np.median(s)/20):.2f}, set {.148/(sF*lo/20):.1f} to {.148/(sF*up/20):.1f}; most a head may move the end rate, first order: {100*sF*np.median(s):.2f} points, set {100*sF*lo:.0f} to {100*sF*up:.0f}; texts for a head at 2: {4*(sF*np.median(s)/e)**2:.0f}; matched fast set, sd a head {np.median(np.sqrt(v[M])):.4f}')
