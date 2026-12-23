"""shr3.py: is the loss of old content the shrink of a least-squares scale? a_pred = -|error|^2 / |T|^2 against the measured a"""
import sys,glob,numpy as np
sys.path.insert(0,'experiments/E-0191/code'); import mkcmp
z=[np.load(f) for f in sorted(glob.glob('experiments/E-0192/loss3b_c*.npz'))]; G=sum(x['G'] for x in z); b=z[0]['bits']; p=z[0]['plan']; m,o=mkcmp.fit(G); rk=lambda v:np.argsort(np.argsort(v)); TT=G[:,:3,:3].sum((1,2)); a=-G[:,3,3]/TT; cr=G[:,:3,3].sum(1)/TT
for n in ('W5S','HX1017','DB7'):
    for w in (2,3,4): i=(p==n)&(b==w)&o; print(n,w,'a measured',np.median(m[i,0]).round(4),'-|e|^2/|T|^2',np.median(a[i]).round(4),'| med |err|',np.median(abs(a[i]-m[i,0])).round(4),'rank r',np.corrcoef(rk(a[i]),rk(m[i,0]))[0,1].round(2),'| <e,T>/|T|^2',np.median(cr[i]).round(4))
