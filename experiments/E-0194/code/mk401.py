"""mk401.py CELL .. [write] (host; CELL kr1 u50 r50): step 401, the branch of round i34 'a fixed state ties the queue': WHERE does the state have to fall? On Falcon-H1R (step 400) the state fixed at GGA+PW mean 4 bit + KV lowered one unit at a time on demand equals the coupled queue (38.6 / 38.6). The same on Qwen3.5-4B
ARMS (causes, no baselines; everything as mk391.py's Oa: plain state code, cap .50, reach rule, prompts, seeds, KV in our order only when the next token does not fit; the fixed widths hold from the first multiple of 128 after the prompt that is 256 or more)
 O4 O6  state fixed at GGA+PW mean 4 / 6 bit (arms A, I) | O8  state 8 bit for ever (arm N) | O5 = Oa's rule at mean 5 bit, for r50, where Oa was never run (u50 Oc, kr1 Oa on file)
FROZEN 2027-01-01 before output; whole right rate, 200 items x 2 seeds a cell, 8K and 4K together, an item's rows resampled together, simultaneous over the four fixed widths (98.75 %); Og at 8K = mean of Og and Ov
 NEEDED: Og - the best fixed width >= 3 with its interval above 0 | NOT NEEDED: upper end against some fixed width < 3 | else open, no more samples
 counters .50: the same with the bar 1.9. Told beside: ended, both ended, and the same inside each fixed arm's own reach (a gain only beyond it = reach)
Forecast (lead): best fixed @5 at 8K (50.0), @4 at 4K; Og ahead by 7 in the main cells, by 0 on the counters"""
import json,sys,numpy as np
AV,sys.argv=sys.argv,sys.argv[:1];import mk391c as B
K9,S,V,J=B.K9,B.S,B.V,B.J;W=json.load(open('wid214.json'));ST={'4':W['G79g4'],'5':W['G79g5'],'6':W['G79g6'],'8':[8]*768}
for c in [a for a in AV[1:] if a!='write']:
    memo={};AR='4568' if c=='r50' else '468'
    for k in([''] if c=='kr1' else '01'):
        D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));R={a:[] for a in AR};oa=json.load(open(f'{K9.SP}/q179{c}{"Oa" if c=="kr1" else "Oc"}{k}.json'))['rows'] if c!='r50' else None
        for i,y in enumerate(D['rows']):
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
            if key not in memo:
                f=next(n for n in S.grid(p,p+L) if n>p and n>=256);z={};q=lambda a:B.build({f:{h:int(w) for h,w in enumerate(ST[a]) if w<8}},B.OWN,p,L,m['M'])
                for a in AR: e,r=q(a);t=J(S.table(e,'Q'));V.walk(t,p,p+L,m['M'],False,False);z[a]=(t,r-p)
                if oa: assert J(S.table(q('5')[0],'Q'))==oa[i]['meta']['tab'],'mean 5 is not Oa'
                memo[key]=z
            for a in AR: z=J(y);assert z['rid'].count('79'+c+'Og')==1;z['rid']=z['rid'].replace('79'+c+'Og','79'+c+'O'+a);z['meta'].update(tab=memo[key][a][0],arm='d79'+c+'O'+a,label='step401',by=f'step 401: state fixed at mean {a}, KV one by one on demand in our order');R[a].append(z)
        for a in AR: 'write' in AV and json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R[a]),open(f'{K9.SP}/q179{c}O{a}{k}.json','x'))
    print(c,len(memo),'tables; mean reach',{a:int(np.mean([v[a][1] for v in memo.values()])) for a in AR})
