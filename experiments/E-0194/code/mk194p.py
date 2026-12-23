"""mk194p.py: step 12 specs. all maths prompts, seed 0: the thinking L22 and S77 wrote freely, to the own close or 8,192 cached tokens (as p_long) -> specs/x_L22.json, x_S77.json; saved log p(close) of the writer next to it (x_NAME.npz) for the replay check"""
import json,numpy as np
R='/SSD/actquant_rloop/';D=R+'E-0191/';G=json.load(open(D+'specs/gold_math.json'));Z={}
for n,F in(('L22',[D+'out/f/fL22_0a.jsonl',D+'out/f/fL22_0b.jsonl']),('S77',[D+'out/f/fS77_0a.jsonl',D+'out/f/fS77_0b.jsonl'])):
    for f in F:
        for l in open(f):
            r=json.loads(l)
            if r['meta']['item'] in G: g=r['gen'];pi=r['prompt_ids'];g=g[:8192-len(pi)-2];c=g.index(248069) if 248069 in g else None;Z.setdefault(n,{})[r['group']]=(dict(rid=r['group']+'_'+n,prompt_ids=r.get('prompt_ids'),hist=g[:c+1] if c is not None else g,meta=dict(think=c if c is not None else len(g),closed=c is not None,set='x',src=r['group'])),np.array([s[1] for s in r['st']],np.float32)[:len(g)])
S={x['group']:x for x in json.load(open(D+'specs/fLUa_0.json'))['rows']};K=sorted(set(Z['S77'])&set(Z['L22']))
for n in Z:
    W=[Z[n][k][0] for k in K]
    for w,k in zip(W,K): w['prompt_ids']=w['prompt_ids'] or S[k]['prompt_ids']
    json.dump(dict(plan='HX1017',rows=W),open(D+f'specs/x_{n}.json','w'));np.savez(D+f'specs/x_{n}.npz',**{w['rid']:Z[n][k][1] for w,k in zip(W,K)});print(n,len(W),'closed',sum(w['meta']['closed'] for w in W),'mean thinking',np.mean([w['meta']['think'] for w in W]).round())
