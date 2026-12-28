"""mk217.py (host): step 217, are the good (maths) and the bad (puzzles) side of a state cut carried by the SAME heads? Same prefixes, first continuation and seeds as step 215 (fR1, fS1); only the widths at the fork differ, KV stays 4 bit
  fH1  HX1017's widths (7.0 MB with queue; found with accuracy before: DIAGNOSIS, no method)
  fL1  only the heads HX1017 holds at 2 bit go to X's last widths, the others stay at 8
  fU1  only the OTHER heads go to X's last widths, those stay at 8        (fL + fU = fS)
FROZEN: SEPARABLE if one arm keeps maths - fR1 >= +18 right (half of fS) with puzzles - fR1 >= -10; NOT if every arm with maths >= +18 loses more than 20 on puzzles; else OPEN. Forecast: fH maths +25, puzzles -8; fL +25, -15; fU +10, -40"""
import json,re,io,zipfile,pickle,numpy as np
C=__file__.rsplit('/',1)[0];s=open(C+'/mk143.py').read();i=s.index('def bits(f):');exec(s[i:s.index('\nsize=lambda',i)])
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';b=bits(A+'E-0183/plans/HX1017.pt').ravel()
import sys;Z=sys.argv[1] if sys.argv[1:] else '1'
d=json.load(open(SP+f'q179c50V_fS{Z}.json'));g=d['rows'][0]['meta']['tab'][0][1]['v'];w=np.full(768,8)
for q,K,h in g: assert K==8;w[h]=q
low=b==2;P=dict(fH=b,fL=np.where(low,w,8),fU=np.where(low,8,w));cn=lambda v:{q:int((v==q).sum()) for q in(8,6,4,3,2)};print('fS',cn(w),'| HX1017',cn(b),'2-bit heads by layer',low.reshape(24,32).sum(1).tolist())
for a,v in P.items():
    grp=[[q,8,[int(h) for h in np.where(v==q)[0]]] for q in(6,4,3,2) if (v==q).any()];R=[]
    for x in d['rows']:
        t=[[n,dict(e,v=grp) if 'v' in e else e] for n,e in x['meta']['tab']];R.append(dict(x,rid=x['rid'].replace('_215fS#','_217'+a+'#'),meta=dict(x['meta'],arm='s217'+a,tab=t,by='step 217')))
    assert all('_217' in r['rid'] for r in R);json.dump(dict(d,rows=R),open(SP+f'q179c50V_{a}{Z}.json','w'));print(a,cn(v),len(R))
