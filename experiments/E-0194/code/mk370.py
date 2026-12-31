"""mk370.py (host): step 370 (review 1231-2145 B1, owed before any credit to allocation). Arm O = arm X with b = c = 0 at every width (joint199.py) on the 100 counter texts of step 369, .50 and .60: X's cuts, widths, tokens, caps, prompts, seeds; the write correction is the only difference. So O and the four PM-KVQ rivals have the same write rule (every write), PW queue and prompt rule, and no correction on either side.
 q179kr1O, q179kr6O by k365o.sh. Parity first: q179xs1O (slow form, K361_SLOW=1), q179xf1O (fast path): 3 rows of q179xf1, cmp357.py xs1O xf1O = same tokens, else no O row is read
FROZEN before any output of X or O (12-31 22:1x), read370.py CAP. Paired by text, 98.75 % (four rivals at once), M = 2.0 of 100 lines:
 (1) ALLOCATION carries content at one write rule, at a cap: O - best rival >= 2.0 and above 0 on all lines for all four, AND above 0 on the lines both wrote for all four, AND fewer recall slips before the first program failure of either arm (upper end < 0) against that best rival. This replaces rule (1) of mk369.py, whose 2.3 threshold rested on other tasks.
 (2) only X passes the same three: the gain is not the allocation's alone: 'our whole method'; the correction is the next question. (X's own frozen comparison of step 369 is still told, as one of whole methods.)
 (3) neither: no content lead on Qwen at the rivals' write rule; G's lead (step 355) is told with its write rule.
 X - O told with its interval: the size of the correction on counters.
ADDED 22:2x (p180), before any output was read: O still rounds with our 2-bit dither and read-shaped rounding, the rivals to nearest. So (1) is credited to ALLOCATION only if q179kr1Op | q179kr6Op (step 372: O's schedule on the rivals' nearest code) passes the same three; O alone passing = our state code without the correction, with the allocation.
Limit: the .60 rivals carry no integer program; room368c.txt says which of them could change by step 368: such a cell's verdict is provisional.
Forecast (lead): X - O 0 to +2 at .50, 0 to +1 at .60; O - best rival +0 to +3 at .50."""
import json,joint199
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a,b in(('kr1X','kr1O'),('kr6X','kr6O'),('xf1','xs1O'),('xf1','xf1O')):
    J=json.load(open(P+f'q179{a}.json'));assert J['driver']=='joint187' and J['cmp']=='U8z' and J['mid']==[[f'V178w{w}',f'U{w}z'] for w in(6,4,3,2)];J.update(driver='joint199',cmp='U8o',mid=joint199.MID)
    for r in J['rows']: assert r['rid'].count('79'+a)==1;r['rid']=r['rid'].replace('79'+a,'79'+b);r['meta'].update(label='step370',arm='d79'+b)
    json.dump(J,open(P+f'q179{b}.json','x'));print(b,len(J['rows']),J['driver'],J['rows'][0]['rid'])
