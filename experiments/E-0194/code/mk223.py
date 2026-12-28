"""mk223.py (host): step 223, step 220's surprise on CALIBRATION items (step 219's 200 items, prefixes at 2,048, seeds, reference hR):
  hW  slow AND cheap: the 162 slowest of the heads X's price lets go to 2 bit (= fW of step 220: benchmark items maths +44.5, puzzles -8.5), to 2 bit; rest 8
  hV  slow AND dear: the heads of the slow half (15 tokens and more) that X's price stops at 3 bit (98 + 77), to 3 bit; rest 8
Set hW was made before any output, from calibration half lives and X's price; that it HELPS was seen on benchmark items, so these items decide.
FROZEN (right; B = mean of the two tasks' differences to hR): CHEAP SLOW CUT PAYS if B(hW) > +3 with lower end > 0 AND puzzles hW - hR >= -10; KILLED if B(hW) <= +3 or puzzles <= -20; else OPEN
  DEAR HEADS CARRY THE HARM AT 3 BIT if puzzles hV - hR <= -20
Forecast (12-28 20:0x): hW maths +35, puzzles -10; hV maths 0, puzzles -25"""
import json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/q179c50V_';f=np.load(A+'E-0194/feat217.npz');w=f['x'];o=np.argsort(f['half'],kind='stable');S=np.load(A+'E-0194/sets220.npz')['slow162'];slow=np.zeros(768,bool);slow[o[384:]]=1;D=np.where(slow&(w==3))[0];print(len(S),len(D),np.isin(S,D).any())
for b,h,q in(('hW',S,2),('hV',D,3)):
    for s in '12':
        d=json.load(open(SP+'hC'+s+'.json'))
        for x in d['rows']: x['meta']['tab'][0][1]['v']=[[q,8,sorted(map(int,h))]];x['rid']=x['rid'].replace('_219hC#','_223'+b+'#');assert '_223' in x['rid'];x['meta'].update(arm='s223'+b,by='step 223')
        json.dump(d,open(SP+b+s+'.json','w'))
