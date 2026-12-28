"""mk225.py (host): step 225, calibration forks as step 223 (same 200 items, prefixes at 2,048, seeds, reference hR). The 98 third-quarter heads (own half life 15 to 79 tokens) that X's price stops at 3 bit:
  hP  those 98 to 3 bit; rest 8        hQ  those 98 to 4 bit; rest 8
FROZEN (puzzles): THE 98 CARRY IT if hP - hR <= -25; NOT if > -10; else OPEN. 4 BIT IS SAFE if hQ - hR >= -5 with lower end > -12; NOT SAFE if <= -15
Decides: whether the dear heads need a floor of 4 bit in the queue (price of 264 to 2,048 B a head) and which heads the retention test takes. Forecast (12-28 21:2x): hP -35, hQ -10"""
import json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/q179c50V_';f=np.load(A+'E-0194/feat217.npz');o=np.argsort(f['half'],kind='stable');q=np.zeros(768,bool);q[o[384:576]]=1;H=np.where(q&(f['x']==3))[0];assert len(H)==98
for b,w in(('hP',3),('hQ',4)):
    for s in '12':
        d=json.load(open(SP+'hC'+s+'.json'))
        for x in d['rows']: x['meta']['tab'][0][1]['v']=[[w,8,sorted(map(int,H))]];x['rid']=x['rid'].replace('_219hC#','_225'+b+'#');assert '_225' in x['rid'];x['meta'].update(arm='s225'+b,by='step 225')
        json.dump(d,open(SP+b+s+'.json','w'))
