"""mk193x.py ARM: spec that continues every forced answer cut at 1,500 tokens (fcARM, fdARM) to the original limit of 16,384 generated tokens; its own text so far is forced, same seed"""
import json, sys
E='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0193'; a=sys.argv[1]; R=[]; n=0
for k in ('fc','fd'):
    O={(r['rid'],r['seed']):r for r in map(json.loads,open(f'{E}/out/{k}{a}.jsonl'))}; S=json.load(open(f'{E}/specs/{k}{a}.json')); assert len(O)==len(S['rows'])
    for s in S['rows']:
        o=O[s['rid'],s['seed']]; n+=1; assert o['gen'][:len(s['hist'])]==s['hist']
        if o['stopped']: continue
        h=o['gen']; assert len(h)==s['n_end']<16384; R.append(dict(s,hist=h,t_b=len(h),n_end=16384,meta=dict(s['meta'],t_close=len(s['hist'])))) 
S['rows']=R; json.dump(S,open(f'{E}/specs/fx{a}.json','w')); print(a,'answers',n,'cut',len(R),{t:sum(r['meta']['task']==t for r in R) for t in('math','zebra')},'extra tokens',sorted(16384-r['t_b'] for r in R)[::12])
