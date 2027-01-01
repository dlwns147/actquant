"""mk402.py SLOTS [write] (host): step 402 (round i35): WHICH starting code makes the content loss on Falcon-H1R-7B? Rows of an400_Z0 (100 counter texts, seeds, prompt 7,476 + 14,336 tokens, nothing lowered), eng402.py, one card type, ONE slot count in all four arms (the 39.3 of step 400 came from 80 slots, so CC is run again)
 CC  state 8 bit + PW coded once in 9 writes, KV 4 bit   XC  state exact (FP32, as the reference)   CX  KV exact (BF16)   XX  both exact
Differs between arms: the named store alone (and its read kernel, test402.py); 'cap' is dropped where a store is exact, no arm reaches it
FROZEN 2027-01-01 before output; right % of 720 lines, texts resampled, simultaneous 98.33 % over three contrasts, M = 1.9
 STATE = XC - CC, KV = CX - CC (what the repair of one code gives back with the other in place), BOTH = XX - CC
 a part is the cause if >= 1.9 with its interval above 0 (both parts can be). BOTH upper end < 1.9 = starting codes closed on Falcon, the 4.7 is engine and sampling. BOTH >= 1.9 above 0 but neither part = joint damage. Else open: sizes told, no more texts
 beside, no verdict: lines both wrote, interaction XX - XC - CX + CC, U - XX (engine and sampling), quarters, recall slips, CC against Z0 at 80 slots (batch arithmetic alone)
Forecast (lead): STATE +2, KV +0.5, BOTH +2.5, U - XX +2"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';B=json.load(open(D+'an400_Z0.json'));n=int(sys.argv[1]);assert all(not r['plan']['ev'] for r in B['rows']) and len(B['rows'])==100;print({k:v for k,v in B.items() if k!='rows'})
for a,s,k in(('CC',0,0),('XC',1,0),('CX',0,1),('XX',1,1)):
    if 'write' in sys.argv: json.dump(dict(B,slots=n,xstate=s,xkv=k),open(D+f'an402_{a}.json','x'));print(a,'written')
