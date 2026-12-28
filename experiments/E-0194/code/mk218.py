"""mk218.py [1|2] (host): step 218 (partner p107), is the puzzle harm of a state cut carried by a FEW slow heads? The fork of step 215 (same prefixes, continuation Z, seeds); fS with 55 heads kept at 8 bit:
  fP  the 55 of step 117 (found on forced benchmark puzzles: DIAGNOSIS, never in a method; 25 end at 2 bit, 30 at 3)
  fC  55 other slow heads (HX1017 above 2 bit), one for one with the same last width and the nearest own half life (feat217.npz)
Same bytes released in both. FROZEN (right, both continuations, items bootstrap):
  FEW HEADS  puzzles fP - fC lower end > 0 AND maths fP - fR >= +18
  DEGREE     puzzles fP - fS and fC - fS both >= +10 and fP - fC interval holds 0
  NEITHER    puzzles fP - fS and fC - fS both < +10
  else OPEN. Forecast (12-28 17:4x): puzzles fS 3, fP 15, fC 6; maths fP, fC within 6 of fS: OPEN to FEW HEADS"""
import json,sys,numpy as np
from scipy.optimize import linear_sum_assignment as lsa
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';f=np.load(A+'E-0194/feat217.npz');q=np.load(A+'E-0194/q117.npz')['q55'].ravel();w=f['x'];hx=f['hx'];H=np.log(np.maximum(f['half'],1e-3));assert q.sum()==55 and (hx[q]>2).all();c=np.zeros(768,bool)
for k in np.unique(w[q]):
    a=np.where(q&(w==k))[0];b=np.where(~q&(hx>2)&(w==k))[0];i,j=lsa(abs(H[a][:,None]-H[b][None]));c[b[j]]=1
assert c.sum()==55 and not (c&q).any();md=lambda m:np.round(np.exp(np.percentile(H[m],[25,50,75])),1).tolist();print('half life P',md(q),'C',md(c),'layers P',q.reshape(24,32).sum(1).tolist(),'C',c.reshape(24,32).sum(1).tolist(),'HX bits P',np.bincount(hx[q].astype(int)).tolist(),'C',np.bincount(hx[c].astype(int)).tolist())
np.savez(A+'E-0194/sets218.npz',P=q,C=c)
for Z in sys.argv[1:] or '12':
    d=json.load(open(SP+f'q179c50V_fS{Z}.json'));g=d['rows'][0]['meta']['tab'][0][1]['v'];v0=np.full(768,8)
    for b,K,h in g: assert K==8;v0[h]=b
    assert (v0==w).all()
    for n,m in(('fP',q),('fC',c)):
        v=np.where(m,8,w);G=[[b,8,[int(h) for h in np.where(v==b)[0]]] for b in(6,4,3,2) if (v==b).any()];R=[dict(x,rid=x['rid'].replace('_215fS#','_218'+n+'#'),meta=dict(x['meta'],arm='s218'+n,tab=[[k,dict(e,v=G) if 'v' in e else e] for k,e in x['meta']['tab']],by='step 218')) for x in d['rows']]
        assert all('_218' in r['rid'] for r in R);json.dump(dict(d,rows=R),open(SP+f'q179c50V_{n}{Z}.json','w'));print(n,Z,len(R),{b:int((v==b).sum()) for b in(8,6,4,3,2)})
