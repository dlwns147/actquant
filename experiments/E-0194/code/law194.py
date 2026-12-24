"""law194.py: did the compensation of weak writes leave forgetting alone? a, b, c refitted from the recorded gram (as cmp191.fitlaw) before (vsp_PLAN) and after (law_out / f*cmp law runs) at unchanged widths. Args: BEFORE:AFTER:NAME files"""
import sys,numpy as np
C='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/coef/'
def law(f):
    G=np.load(f)['gram'].astype(float).sum(0);A=G[...,:3,:3];y=G[...,:3,3];s=np.sqrt(np.maximum(np.diagonal(A,axis1=-2,axis2=-1),1e-300));return np.stack([[np.linalg.lstsq(A[l,h]/s[l,h][:,None]/s[l,h][None],y[l,h]/s[l,h],rcond=None)[0]/s[l,h] for h in range(32)] for l in range(24)]),G
own=np.load(C+'L22_lin.npz')['a']!=0;mem=np.load(C+'RES16.npz')['mem']
for z in sys.argv[1:]:
    f,g,n=z.split(':');(x,G),(y,_)=law(f),law(g);ok=G[...,1,1]>0;F=(x[...,0]<-.01);q=lambda v:np.percentile(v,[10,50,90]).round(3).tolist()
    for t,m in(('all',ok),('forgetting heads',F),('the 22',own),('others long memory > 40',~F&(mem>40))): print(f'{n} {t} {int(m.sum())}: a {q(x[m][:,0])} -> {q(y[m][:,0])}, sum {x[m][:,0].sum():.2f} -> {y[m][:,0].sum():.2f} | b {q(x[m][:,1])} -> {q(y[m][:,1])} | c median {np.median(x[m][:,2]):.3f} -> {np.median(y[m][:,2]):.3f}')
    d=y[...,0]-x[...,0];print('  heads whose a moves by more than .01:',int((abs(d)>.01).sum()),'more forgetting',int((d<-.01).sum()),'less',int((d>.01).sum()),'correlation of a before / after %.3f'%np.corrcoef(x[...,0].ravel(),y[...,0].ravel())[0,1])
