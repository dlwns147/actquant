"""read299b.py TAG PARTS..: step 299 at the 8K / 16K plans (c5) or the control without write correction (c6, against each and fill of c4 / c5)"""
import numpy as np,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_%s_%s.npz';P4=('0-2','2-4','4-6','6-8');V={}
for t,ps in(('c4',P4),('c5',P4),('c6',('0-4','4-8'))):
    if t=='c6' and 'c6' not in sys.argv: continue
    Z=[np.load(D%(t,p)) for p in ps];k=np.concatenate([z['kl'][:,0] for z in Z])/2.048;assert k.shape[0]==8 and np.isfinite(k).all();V.update({str(n):k[:,i] for i,n in enumerate(Z[0]['names'])})
I=np.random.default_rng(0).integers(0,8,(20000,8));r=lambda a,b:'%.3f [%.3f, %.3f]'%(V[a].mean()/V[b].mean(),*np.quantile(V[a][I].mean(1)/V[b][I].mean(1),[.025,.975]))
for n in V:
    if n.endswith(' each') and n[0] in 'N234': b=n[:-5];print(f'{b:22s} each {V[n].mean():6.2f} fill {V[b+" fill"].mean():6.2f} = {r(b+" fill",n)}'+(f' | each without correction {V[n+" nocorr"].mean():6.2f} = {r(n+" nocorr",n)}; fill / that {r(b+" fill",n+" nocorr")}' if n+' nocorr' in V else ''))
