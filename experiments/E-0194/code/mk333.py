"""mk333.py specs | queue (host): step 333, i23's --then after SP / G2 <= .90 (.709): the rival price of owed 28, MEASURED one-cut KL a head (hy333.py), Falcon-H1R-7B.
specs  m333_h1r7_0..7, one text each: the 8 set A texts of the stored-path price (T 3,072), counters first
queue  prices: measured KL a token at 4 and 2 bit; 3 bit = stored-path price x geometric mean of the two ratios measured / stored-path; 8 and 6 bit = stored-path x the ratio at 4 (ratios with both sides floored at 1e-12)
       ARMS  M2 = heads in the measured order at SP's state bytes at every moment, SP's KV cuts (head choice alone); MJ = one queue with the measured state price and the same KV price. exact again as row 0. Same 8 unseen texts, plans, cap as rq328_h1r7_a50
FROZEN 12-31 11:3x, before any measured cut was seen. KL over 8 texts to the shortest reach, bootstrap over texts. Better of M2 / SP and MJ / SP:
  >= .95 = the stored-path price is at the ceiling of single-head prices here: head choice needs no better score, next is where answers show it
  < .90 with the interval below 1 = room is left: name the heads where the prices differ, before any answers
  between, or an interval holding 1 below .95 = open, told so
Told beside: rank of measured with SP and with GGA at 4 and 2 bit; share of heads within [.5, 2]; counters apart from the rest. Limit: measured on 8 texts, SP priced on 16 (its halves agree at .94 to .97), one cut at a time on an otherwise exact model
Forecast (lead): MJ / SP .93 to 1.05; 2 bit is where they differ (level there 11 to 150 x too high)"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
if sys.argv[1]=='specs':
    I=json.load(open('../info322_h1r7.json'));R={}
    for i in range(8): J=json.load(open(D+f'E-0191/specs/pr328_h1r7_{i}.json'));R.update({r['rid']:r for r in J['rows']})
    for i,t in enumerate(sorted(I['A'],key=lambda t:not t.startswith('cnt'))): json.dump(dict(model=J['model'],T=J['T'],rows=[R[t]]),open(D+f'E-0191/specs/m333_h1r7_{i}.json','x'));print(i,t,len(R[t]['prompt_ids']))
