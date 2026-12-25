"""drift79.py FILE...: partner p33: does the scaled residual change the realized forgetting? Per freed head: applied coefficient along the old state, about s x mean(|R| / |M0|) x mean cos(R, M0), beside the law's a (FU) for the slow heads FD scales; difference to the same heads unscaled (step 71's C2). Host"""
import sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';s=np.load(D+'specs/t79_FD.npz')['s'];M=s<1;a=np.load(D+'out/coef/FU_lin.npz')['a'];mem=np.load(D+'out/coef/RES16.npz')['mem']
def co(f):
    z=np.load(f,allow_pickle=True);n=[str(x) for x in z['names']];t=z['st'].astype(float).sum(0);w=np.maximum(t[...,0],1);g=lambda k:t[...,n.index(k)]/w;return g('sum_s')*g('R_over_M')*g('cos_R_M'),t[...,n.index('lag1_cos_applied')]/np.maximum(t[...,n.index('lag1_pairs')],1),g('cos_R_M')
R={f:co(D+'out/f/'+f) for f in sys.argv[1:]};q=lambda v:'median %+.4f [%+.4f, %+.4f]'%(np.median(v),*np.percentile(v,(10,90)))
print('law a',q(a[M]),'sum %.2f'%a[M].sum(),'own decay per write 1/mem',q(1/mem[M]))
for f,(k,l,c) in R.items(): print(f[:24],'| applied coefficient',q(k[M]),'sum %+.3f'%k[M].sum(),'| share of the law\'s forgetting put back',q(k[M]/np.minimum(a[M],-1e-4)*-1),'| cos',q(c[M]),'| lag one',q(l[M]))
