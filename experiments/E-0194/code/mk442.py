"""mk442.py [write] (host; step 442, partner p220 and Gemini's On-H of i59). FROZEN 2027-01-02 18:1x before output. Step 440's lead over PM-KVQ on @5 (+3.61), cut at that rival's own token limit, is +3.01 [1.21, 4.81] (p220); +1.44 [-0.13, 3.03] of it lies between our two early lots (OnM) and PM-KVQ itself (HM), named by nobody. IS THAT REST OUR DRIVER'S START (state at 8 bit until its first table entry, no exact first KV token; 57 of 100 texts part before any KV cut, step 393) OR THE CHOICE OF UNITS?
Arms, counters .50, Qwen, 100 texts x 2 draws, 100 slots, one KV code a width: OdM = all 64 units at once at PM-KVQ's two tokens, same 5-bit state, in OUR driver (Od of step 393, nested); OdMB, HMB, OgMB = second draws (seed + 500000). On file: OnM OnMB OaM OaMB OgM HM
Reading (read442.py): right % of 720 lines, every text cut at HM's longest text, mean of two draws, texts resampled, 95 %, bar 1.9
 START   OdM - HM with lower end > 0: that part of every lead over PM-KVQ is our driver's, is taken off the lead in the table, and the start is repaired before the lead is told again; >= 1.9: the lead row is withdrawn until then
 UNITS   OnM - OdM >= 1.9 with lower end > 0: which units are cut early counts
 NEITHER both upper ends < 1.9, or open: the lead is told as a package, no part named
 LEAD    OgM - HM inside HM's limit, two draws: told beside it
Forecast (lead): OdM - HM +0.9, OnM - OdM +0.4, lead +2.8"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for s,b,o in(('Od','OdM',0),('Od','OdMB',500000),('HM','HMB',500000),('OgM','OgMB',500000)):
    D=json.load(open(f'{P}q179kr1{s}.json'));assert len(D['rows'])==100
    for y in D['rows']: assert y['rid'].endswith('79kr1'+s);y['rid']=y['rid'][:-len(s)]+b;y['seed']+=o;y['meta'].update(arm='d79kr1'+b,label='step442',by='step 442: '+s+', nested fresh KV code'+(', draw 2' if o else ''))
    assert len({y['seed'] for y in D['rows']})==100;print(b,D['driver'],D['rows'][0]['rid'],D['rows'][0]['seed'])
    if 'write' in sys.argv: json.dump(D,open(f'{P}q179kr1{b}.json','x'))
