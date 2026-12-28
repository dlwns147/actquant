"""mk227.py (container, gs14): step 227, the SAME given text under every cut: which tokens lose, and do they tell harmful from harmless cuts without any label? Texts: the free texts of arm hR (nothing lowered; steps 219 on, calibration items, seed 1) that still think at 6,144 new tokens, cut there and given token by token; heads lowered at 2,048 as in the forks, KV 4 bit, no cap
ARMS (spec q179c50V_g<arm>): gR nothing | gA quarter A 2 bit | gW 162 slow cheap 2 bit | gG quarter D 3 bit || gV 175 slow dear 3 bit | gC quarter C 2 bit | gF quarter C 3 bit | gD quarter D 2 bit. Left four harmless on puzzles, right four harmful (known, forks)
READ, FROZEN: loss of a token = log p_R - log p_arm of the given token, and p_R - p_arm. Kinds of token: house / clue digit, attribute value, line start, other. Per arm the mean by kind, windows of 1,024, puzzles. TELLS THEM APART if the smallest of (V, C, F, D) >= 2 x the largest of (A, W, G) at digits + values; beside it the same for ALL tokens (what a mean price sees) and by X's price. DEAD as a label-free score of harm if not.
Forecast (lead, 12-28 22:0x): digits + values yes (V .010, W .003 nats), all tokens no"""
import json
SP='/SSD/actquant_rloop/E-0191/specs/';B='/SSD/actquant_rloop/E-0194/b/';N=6144;TE=248069;rd=lambda n:json.load(open(SP+n+'.json'))
g={}
for l in open(B+'q179c50V_hR1.jsonl'):
    x=json.loads(l)
    if len(x['gen'])>N and TE not in x['gen'][:N]: g[x['group']]=x['gen'][:N]
for a in 'RAWGVCFD':
    d=rd(f'q179c50V_h{a}1');R=[]
    for x in d['rows']:
        if x['group'] not in g: continue
        p=len(x['prompt_ids']);m=dict(x['meta']);last=(p+N-1)//128*128;t0=m['tab'][0];E={} if a=='R' else {t0[0]:{'v':t0[1]['v']}};E.setdefault(last,{})['l']=[['K',0,0,3]];m.update(tab=[[k,E[k]] for k in sorted(E)],last=p+N,arm='s227g'+a,by='step 227')
        R.append(dict(x,rid=x['rid'].rsplit('_',1)[0]+f'_227g{a}#1',hist=g[x['group']],t_b=N,n_end=N,meta=m))
    R.sort(key=lambda r:r['rid']);json.dump(dict(d,mf=min(len(R),100),rows=R),open(SP+f'q179c50V_g{a}1.json','w'));print(a,len(R),{t:sum(r['meta']['task']==t for r in R) for t in('math','zebra')},[(k,list(e)) for k,e in R[0]['meta']['tab']],flush=True)
