"""mk220.py (host): step 220, is the puzzle harm the slow heads AT 2 BIT (old content lost a write 4.45 % there, .46 % at 3 bit) ? Fork of step 215, same prefixes, seeds, references fR, fS (side_215.json)
  slow162 = of X's 573 heads that end at 2 bit, the 162 with the longest OWN half life (feat217.npz, calibration texts; HX1017 not used)
  fT  X's last widths, slow162 at 3 bit instead of 2: 162 x 1,280 B = .21 MB more, about 45 tokens of 2-bit KV
  fW  only slow162 lowered, to 2 bit; every other head stays 8
WHY: step 217 fH (HX1017: the 347 slow heads at 3 bit and up, none at 2) puzzles 59.5; fU (162 of them at 2) 1.5; step 218: sparing 55 slow heads, 25 of them from 2 bit, saves nothing
FROZEN (right, items bootstrap): 2-BIT SLOW HEADS if puzzles fT - fS >= +25 with lower end > 0 AND puzzles fW - fR <= -25; NOT if puzzles fT - fS < +10; else OPEN. Beside it: maths fT - fR (worth using only if >= +18).
Forecast (12-28 18:5x): puzzles fT 40, fW 10; maths fT 55, fW 40"""
import json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';f=np.load(A+'E-0194/feat217.npz');w=f['x'];H=f['half'];hx=f['hx'];two=np.where(w==2)[0];S=two[np.argsort(-H[two],kind='stable')[:162]]
print('2-bit heads',len(two),'slow162 half life min / median %.1f / %.1f'%(H[S].min(),np.median(H[S])),'rest max %.1f'%np.delete(H[two],np.argsort(-H[two],kind='stable')[:162]).max(),'HX1017 above 2 bit in it',int((hx[S]>2).sum()))
t=w.copy();t[S]=3;u=np.full(768,8);u[S]=2;np.savez(A+'E-0194/sets220.npz',slow162=S)
for Z in '12':
    d=json.load(open(SP+f'q179c50V_fS{Z}.json'))
    for n,v in(('fT',t),('fW',u)):
        G=[[b,8,[int(h) for h in np.where(v==b)[0]]] for b in(6,4,3,2) if (v==b).any()];R=[dict(x,rid=x['rid'].replace('_215fS#','_220'+n+'#'),meta=dict(x['meta'],arm='s220'+n,tab=[[k,dict(e,v=G) if 'v' in e else e] for k,e in x['meta']['tab']],by='step 220')) for x in d['rows']]
        assert all('_220' in r['rid'] for r in R);json.dump(dict(d,rows=R),open(SP+f'q179c50V_{n}{Z}.json','w'));print(n,Z,len(R),{b:int((v==b).sum()) for b in(8,6,4,3,2)})
