"""mk407.py [write] (host): step 407, round i38 (Claude; Codex's write-rule test put behind): IS THE LENGTH WALL OURS? At .50 nearly every miss of the main cells is a text cut by full memory. room76.py (free): the wholly uncompressed original, on a draw that did not choose the item, ends inside the same wall in 71 to 83 % (4K), 76 to 83 % (8K), 83 to 91 % (16K) of our items; the method in 61, 63, 63 %. So 10 to 25 points lie between, the largest loss on record, made of (W4 weights, old prompt form, engine) + (start codes) + (cuts). This step takes the CUTS alone
 Oz  nothing lowered: state 8 bit, KV 4 bit, above the cap (as step 399's Oz: one head of 768 goes to 2 bit at Og's first step, the launcher wants a low store at work), run to the cell's target length. Items, seeds, prompt rule, state code as Og. 60 slots (KV at 4 bit does not fit at 100; Og ran at 100: other batch, so other texts, no bias expected, Falcon 50 against 80 slots -0.10)
 The exact rows (state exact, KV exact, both, W4 kept) are question 2, the user's: NOT run here
FROZEN 2027-01-01 before output. Share of texts that END INSIDE the item's own .50 wall (largest token of Og's walk for that prompt), 200 items a cell, an item's draws together (Oz 2, Og 4: Og, Ov), cells apart and the mean of the three; 98.33 % a cell, M = 3
 CUTS LENGTHEN: Oz - Og >= 3 above 0: what is lowered, and when, costs endings after all, and the order has room there
 CUTS DO NOT: upper end < 3: the whole gap to the original lies in the start codes or in W4: only the exact rows can say which; no order, price or score can win it
 else open. Told beside: right inside the wall, by task, the original's share, tokens of texts both end
Forecast (lead): 4K 0, 8K +2, 16K +4; Claude: about 0"""
import sys,json
AV,sys.argv=sys.argv,sys.argv[:1];import mk391c as B
K9,S,V,J=B.K9,B.S,B.V,B.J;SP=K9.SP;big=1<<28
for c in('r50','u50','v50'):
    memo={}
    for k in '01':
        D=json.load(open(f'{SP}/q179{c}Og{k}.json'))
        for y in D['rows']:
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end']
            if (p,L) not in memo:
                h0=next(h for n,e in m['tab'] for w,g in e.get('m',[]) if w==2 for h in g);n0=next(n for n,e in m['tab'] if 'm' in e);t=J(S.table([(n0,'s',h0,2)],'Q'));w=V.walk(t,p,p+L,big,False,False);r=max(V.walk(m['tab'],p,p+L,m['M'],False,False));memo[p,L]=(t,r-p);e=max(w);assert e>=p+L-128 and w[e][2]==[64,0,0],(p,e,w[e])
            assert y['rid'].count('79'+c+'Og')==1;y['rid']=y['rid'].replace('79'+c+'Og','79'+c+'Oz');m.update(tab=memo[p,L][0],M=big,arm='d79'+c+'Oz',label='step407',by='step 407: nothing lowered, above the cap')
        if 'write' in AV: json.dump(D,open(f'{SP}/q179{c}Oz{k}.json','x'))
    print(c,len(memo),'prompt lengths; wall of Og, new tokens',min(x[1] for x in memo.values()),max(x[1] for x in memo.values()),'target',L)
    if 'write' in AV: json.dump({str(p):x[1] for (p,_),x in memo.items()},open(f'wall407_{c}.json','x'))
