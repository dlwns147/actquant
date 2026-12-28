"""mk221.py (host): step 221, step 219's two slow quarters at 3 BIT instead of 2 (same 200 calibration items, prefixes, seeds; reference hR). hF = third quarter (own half life 15 to 79 tokens), hG = last quarter (80 to 784)
Why: at 2 bit a write loses about 4.45 % of old content, at 3 bit .46 %. If lost retention is the carrier, both effects shrink with the width: half life 32 -> 10 (2 bit) or 27 (3 bit); 142 -> 14 or 73.
FROZEN (right): RETENTION if puzzles hF - hC lower end > 0 with hF - hR >= -10 AND maths hG - hR below maths hD - hR with its interval below 0. NOT if puzzles hF - hR <= -30. else OPEN.
Forecast (12-28 19:5x): puzzles hF -4, hG -10; maths hF 0, hG +15"""
import json
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_'
for a,b in(('hC','hF'),('hD','hG')):
    for s in '12':
        d=json.load(open(SP+a+s+'.json'))
        for x in d['rows']: v=x['meta']['tab'][0][1]['v'];assert len(v)==1 and v[0][:2]==[2,8] and len(v[0][2])==192;v[0][0]=3;x['rid']=x['rid'].replace('_219'+a+'#','_221'+b+'#');assert '_221' in x['rid'];x['meta'].update(arm='s221'+b,by='step 221')
        json.dump(d,open(SP+b+s+'.json','w'));print(b+s,len(d['rows']))
