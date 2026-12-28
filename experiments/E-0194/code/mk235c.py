"""mk235c.py (host): step 235, FIVE MORE UNSEEN HEAD SETS (p113: with three, a form could get all unseen ones wrong and still pass). Same 160 puzzles, seeds, cut at 2,048. Drawn by rule, no outcome known: S 48 random heads 2 bit | T 384 random heads 4 bit | U all heads of layers 0 to 5, 3 bit | Y all heads of layers 18 to 23, 3 bit | Z 192 random heads 2 bit
FROZEN beside mk235.py's rule: over the EIGHT unseen sets (J K L S T U Y Z) alone, Spearman of forecast and loss; a new form (DS, CX, OP, SO, RK) is taken only if it is higher there than BOTH plain rivals, forward KL (FK) and mean entropy rise (DH), by .1 or more, or they fail (< .7) where it passes (>= .7); else the plain one is kept. All 160 texts for the verdict, the replayed ones beside it"""
import json,random
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_';d=json.load(open(SP+'jA1.json'));K8=d['rows'][0]['meta']['tab'][0][1]['v'][0][1];rg=random.Random(2350)
V=dict(S=[2,rg.sample(range(768),48)],T=[4,rg.sample(range(768),384)],U=[3,range(192)],Y=[3,range(576,768)],Z=[2,rg.sample(range(768),192)])
for a,(b,h) in V.items():
    for x in d['rows']: x['meta']['tab'][0][1]['v']=[[b,K8,sorted(h)]];x['meta']['arm']='s235'+a;x['rid']=x['rid'].split('_')[0]+f'_235{a}#1'
    json.dump(d,open(SP+f'j{a}1.json','w'));print(a,b,len(h))
