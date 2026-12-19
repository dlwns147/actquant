import numpy as np
exec(open(__import__('os').environ['TMPDIR']+'/q2.py').read().split("# time law")[0].replace("print(","(lambda *a:None)("))
q=np.load('../E-0128/results/p52/calib152.npz',allow_pickle=True);c=q['cost'];w=q['widths'];
import sys;p=sys.stdout.write
p(f"widths {w}\n")
for i in range(len(w)-1):
    a,b=w[i],w[i+1]
    if b>8: continue
    r=np.log(c[:,i]/c[:,i+1])/(b-a); r=r[np.isfinite(r)]; p(f"Eq8 {a}->{b} drop/bit {np.round(np.percentile(r,[25,50,75]),2)}\n")
# heldout: predict log tan2 at width from a plan family: train pairs on DB7/a/b , test on HX/HG/c/d: rival = eq8 slope, ours = 0.6, none
t=4096; D=np.stack([R[n][1][t] for n in names])
tr=[i for i,n in enumerate(names) if n=='DB7' or n[0] in'ab']; te=[i for i,n in enumerate(names) if i not in tr]
step={2:np.log(1/1.),3:0,4:0,6:0,8:0}
e={'0 (width ignored)':[], '4^-b':[], '2^-b':[], 'Eq.8 own drop':[]}
iw={int(x):j for j,x in enumerate(w)}
for l in range(24):
  for h in range(32):
    for bt in(2,3,4,6,8):
      T=[D[i,l,h] for i in te if W[i,l,h]==bt]
      S=[(W[i,l,h],D[i,l,h]) for i in tr]
      if not T or any(s[0]==bt for s in S): continue
      bs,ds=S[0]; db=bt-bs; y=np.mean(T)
      e['0 (width ignored)'].append(y-ds); e['4^-b'].append(y-(ds-1.386*db)); e['2^-b'].append(y-(ds-.693*db))
      e['Eq.8 own drop'].append(y-(ds+np.log(c[l*32+h,iw[bt]]/c[l*32+h,iw[int(bs)]])))
for k,v in e.items(): v=np.array(v); p(f"{k}: n={len(v)} mean err {v.mean():.2f} RMSE {np.sqrt((v**2).mean()):.2f} median|err| {np.median(abs(v)):.2f}\n")
