"""mk229.py (container, gs14): step 229: WHOLE given texts, answer included. Texts: puzzles of arm hR (nothing lowered, calibration items, seeds 1 and 2; the first of an item) that closed the thinking and ended by themselves within 12,288 new tokens, given token by token to the last one; heads lowered at 2,048 as in the forks. Arms aR nothing | aA | aW | aG | aV | aF as mk227.py
WHY: XW's puzzles in the main table fail with a RIGHT grid and broken key names, or no parsable answer (fmt228.txt: N8 .60 43 of 45 ended-wrong texts), never with a wrong deduction. Step 227 measured inside the thinking only, where W's entropy hardly moves
FROZEN: tokens of the answer (after </think>), and among them the KEY tokens (inside the quoted keys of the solution block). W'S HARM IS VISIBLE WITHOUT A LABEL if at key tokens W's mean entropy change >= 3 x the larger of A and G, or its mean loss is. Then the price is measured over whole texts, phase by phase, not over the thinking alone. NOT visible: the format is lost only in W's own texts, and no given-text score can protect it
Forecast (lead, 12-28 22:5x): visible by loss (W about .02 nats, A, G below .003), entropy likely too"""
import json
SP='/SSD/actquant_rloop/E-0191/specs/';B='/SSD/actquant_rloop/E-0194/b/';TE=248069;rd=lambda n:json.load(open(SP+n+'.json'))
g={}
for s in '12':
    for l in open(B+f'q179c50V_hR{s}.jsonl'):
        x=json.loads(l);q=x['gen']
        if x['meta']['task']!='math' and x['stopped'] and TE in q and 2560<len(q)<=12288: g.setdefault(x['group'],q)
for a in 'RAWGVF':
    d=rd(f'q179c50V_h{a}1');R=[]
    for x in d['rows']:
        if x['group'] not in g: continue
        h=g[x['group']];N=len(h);p=len(x['prompt_ids']);m=dict(x['meta']);last=(p+N-1)//128*128;t0=m['tab'][0];E={} if a=='R' else {t0[0]:{'v':t0[1]['v']}};ok=a=='R' or last>t0[0];E.setdefault(last,{})['l']=[['K',0,0,3]];m.update(tab=[[k,E[k]] for k in sorted(E)],last=p+N,arm='s229a'+a,by='step 229')
        if not ok: print('skipped',N,p,t0[0],last);continue
        R.append(dict(x,rid=x['rid'].rsplit('_',1)[0]+f'_229a{a}#1',hist=h,t_b=N,n_end=N,meta=m))
    R.sort(key=lambda r:(-r['n_end'],r['rid']));json.dump(dict(d,mf=min(len(R),100),rows=R),open(SP+f'q179c50V_a{a}1.json','w'));print(a,len(R),sum(r['n_end'] for r in R),[r['n_end'] for r in R][:3],flush=True)
