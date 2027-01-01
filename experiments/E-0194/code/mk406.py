"""mk406.py [write] (host): step 406, round i37 (Codex, Claude apart name the same arm): WHY do the joint queue Og and the plain rule Ol reverse between 8K and 4K (step 404: +6.25, -6.50)?
 Ot (Lt)  Ol, but the state goes from 8 bit to GGA+PW mean 5 bit (G79g5) at the first multiple of 128 where the next token does not fit, not after the prompt; from there table for table as Ol (asserted). Differs from Ol ONLY in the state's width while memory is free
 New sampling draws (seed + 5,000,000, those of Ov at 8K): Ov at 4K = Og; Om = Ol; Ou = Ot, both cells. So each of the three arms has four draws an item in each cell
Same items, cap .50, code, units, 100 slots. Ot keeps Ol's end (heads 760, 761 at 3 bit, p197): at most 7 texts reached it
FROZEN 2027-01-01 before output; whole right rate, 200 items a cell, an item's draws together, 97.5 %, M = 3, cells read APART
 (a) NOISE: Og - Ol at 4K on the new draws alone >= 0 = the reversal was noise
 (b) NEEDLESS HOLD: Ot - Ol at 8K >= 3 above 0 = a state held low while nothing needed the bytes costs answers; dead if the upper end < 3
 (c) HORIZON: Ot - Og at 4K >= 3 above 0 = once memory is full our exchange rate is wrong with few tokens left; dead if the upper end < 3
 (b) and (c) = a price by the tokens a cut will be held is built; neither = order tests on these cells END, Og stays the working method without a claim for its prices (Ol's 5 bit was picked on these very items). All of it is told as ENDING; no content claim
Forecast (lead): new 4K draws -2, (b) +2, (c) +3; Claude (b), (c) hold; Codex (b)"""
import json,sys
AV,sys.argv=sys.argv,sys.argv[:1];import mk404 as Q
K9,S,V,J,G5=Q.K9,Q.S,Q.V,Q.J,Q.G5;SP=K9.SP;st0=lambda t,p:[(n,e) for n,e in t if n>p]
def cum(t):
    "table -> state and KV actions in order, as (token, event)"
    return [(n,json.dumps(e,sort_keys=True)) for n,e in t]
for c in('u50','r50'):
    memo={};first=[]
    for k in '01':
        L=json.load(open(f'{SP}/q179{c}Ol{k}.json'));O=json.load(open(f'{SP}/q179{c}Og{k}.json'));out={'Ot':[],'Ou':[],'Om':[]}
        for y,o in zip(L['rows'],O['rows']):
            assert y['seed']==o['seed'] and y['prompt_ids']==o['prompt_ids'];p,N,M=len(y['prompt_ids']),y['n_end'],y['meta']['M'];key=(p,N,M)
            if key not in memo:
                so=[(h,w) for n,e in o['meta']['tab'] for w,g in e.get('m',[]) for h in g];a=96+768*K9.c(8)+K9.WIN;f=next(n for n in S.grid(p,p+N) if a+K9.kvb(n//128,[4]*64)>M)
                e,r=Q.build(so,{f:{h:int(w) for h,w in enumerate(G5) if w<8}},p,N,M);t=J(S.table(e,'Q'));l=y['meta']['tab'];ls=min(n for n,x in l if x.get('m'));lk=min(n for n,x in l if 'l' in x);assert f<lk,(f,lk)
                A=[x for x in cum(t) if x[0]!=f];B=[x for x in cum(l) if x[0]!=ls];assert A==B,('tail differs from Ol',p);assert dict(cum(t))[f]==dict(cum(l))[ls],'the 5-bit event differs'
                w,w0=V.walk(t,p,p+N,M,False,False),V.walk(l,p,p+N,M,False,False);assert max(w)==max(w0);memo[key]=t;first.append((ls-p,f-p,lk-p))
            for a in out:
                z=J(y);z['rid']=z['rid'].replace('79'+c+'Ol','79'+c+a);assert z['rid']!=y['rid'];z['meta'].update(arm='d79'+c+a,label='step406')
                if a!='Om': z['meta'].update(tab=memo[key],by='step 406: Ol with the 5-bit state set when memory first fills')
                if a!='Ot': z['seed']=int(z['seed'])+5000000
                out[a].append(z)
        if c=='r50':
            out['Ov']=[]
            for o in O['rows']: z=J(o);z['rid']=z['rid'].replace('79r50Og','79r50Ov');z['seed']=int(z['seed'])+5000000;z['meta'].update(arm='d79r50Ov',label='step406');out['Ov'].append(z)
        for a,R in out.items():
            assert len(R)==200==len({z['rid'] for z in R})
            if 'write' in AV: json.dump(dict({q:v for q,v in L.items() if q!='rows'},rows=R),open(f'{SP}/q179{c}{a}{k}.json','x'))
    import numpy as np;print(c,len(memo),'tables; new tokens, mean: Ol state at 5 bit from %d, Ot from %d, first KV step of both %d'%tuple(np.mean(first,0)))
