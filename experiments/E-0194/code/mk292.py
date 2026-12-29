"""mk292.py (host): STEP 292, DIAGNOSIS, over the cap on purpose, no method: q179t50WXH = X on the counters going on after its end with ITS OWN last places (no row cut, no further width cut), given five more 2-bit KV blocks of memory
QUESTION: arm M's content falls from 33 to 19, 12, 7, 5 % right a line in the four blocks after X's end. Is that the rows, or X's own last cuts (241 heads to 2 bit in its last block; damage of a low width grows over about 1,000 tokens)?
FROZEN: added right lines from token 6,285 to 6,797 (ext290.py), as a share of the uncut 1,381: M has .24. X-on >= .60: the rows do it (their price, taken on an exact state, does not hold on a 2-bit state). X-on <= .35: X's own last cuts doom the text, reach after X's end is worth nothing in any form and what must improve is the last three blocks BEFORE it. Between: both"""
import json,numpy as np,sched179 as S
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';d=json.load(open(SP+'q179t50WMH.json'));t=[x for x in d['rows'][0]['meta']['tab']];x=json.load(open(SP+'q179t69XH.json'))['rows'][0];last=x['meta']['tab'][-1][0];t=[e for e in t if e[0]<=last];assert len(t)==len(x['meta']['tab'])
M=x['meta']['M']+5*589824
for y in d['rows']: y['rid']=y['rid'].replace('50WMH','50WXH');y['meta'].update(tab=t,M=M,by='step 292, X past its cap',arm='d79t50WX')
print('extra bytes',M-x['meta']['M'],'steps',len(t));json.dump(d,open(SP+'q179t50WXH.json','x'))
