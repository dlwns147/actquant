"""mk387.py [write] (host): step 387, round i30 (Codex), side reading, NO GATE: KL to the exact model on given texts of the two plans of step 383, on the code that is run (P: nearest, PW), at every write (/1) and once in 9 (/9). Rows with OUR cuts are on file (rq377L_0..7: 7,500 tokens; rq377_0..15: 2,650; arms P/1, P/9); here the same texts with GGA+PW's head order at the same state bytes (mk383.follow): rq387L_0..7, rq387_0..15, arms exact, P/1, P/1+, P/9. KV exact
READ (frozen): R = sum KL Og / sum KL Op over the same tokens, texts resampled. /1 below 1 and /9 above 1, both intervals off 1 = the write rule turns the order round, KL on the code that is run agrees with the answers; /1 above 1 = KL on given texts orders these plans against the answers, so no price is judged by it any more"""
import json,sys,numpy as np,mk179 as K9,mkw322 as W
src=open('mk383.py').read();ns=dict(np=np,K9=K9,W=W,O=W.gga_queue(),by=lambda v:sum(K9.c(int(x)) for x in v));exec(src[src.index('def follow('):src.index("for c in('u50'")],ns)
for a,b in [(f'rq377L_{i}',f'rq387L_{i}') for i in range(8)]+[(f'rq377_{i}',f'rq387_{i}') for i in range(16)]:
    d=json.load(open(f'{K9.SP}/{a}.json'));d['arms']=['exact','P/1','P/1+','P/9'];d['rule']='mk387.py'
    for r in d['rows']:
        c=[[n,e['m']] for n,e in r['tab'] if 'm' in e];assert c==r['cuts'],(a,'cuts are not the table');t,x=ns['follow'](r['tab']);r['tab']=t;r['cuts']=[[n,e['m']] for n,e in t if 'm' in e]
        print(b,r['rid'],len(c),'->',len(r['cuts']),'state cuts; last widths unlike',round(float(x),3) if np.isscalar(x) else x)
    if 'write' in sys.argv: json.dump(d,open(f'{K9.SP}/{b}.json','x'))
