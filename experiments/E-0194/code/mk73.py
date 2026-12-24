"""mk73.py: step 73 specs t73_{F,H}.json (plan F1 / HX1017; same rows), maps t73_{A1,K0}.npz (all 1 = codec, all 0). Host"""
import json,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=D+'E-0191/specs/';TE=248069;S=json.load(open(R+'t68_K1_0.json'))['rows']
G={n:{r['group']:r for f in sorted(glob.glob(D+f'E-0194/b/{n}_0[0-7].jsonl')) for r in map(json.loads,open(f))} for n in('F1u','HC')};o=[]
for i,r in enumerate(S):
    w=('F1u','HC')[i%2];x=G[w][r['group']];assert x['prompt_ids']==r['prompt_ids'];g=x['gen'][:4096];c=TE in g;g=g[:g.index(TE)+1] if c else g
    if not c and len(g)<4096: g=g[:-1]
    o.append(dict(r,rid=r['group']+'_73',hist=g,t_b=len(g),after='forced',actions=[],n_end=len(g),meta=dict(r['meta'],writer=w,closed=int(c))))
for n,p in(('F','F1'),('H','HX1017')): json.dump(dict(plan=p,rows=o),open(R+f't73_{n}.json','w'))
np.savez(R+'t73_A1.npz',s=np.ones((24,32),int));np.savez(R+'t73_K0.npz',s=np.zeros((24,32),int));print(len(o),{w:(sum(x['meta']['writer']==w for x in o),sum(x['meta']['closed'] for x in o if x['meta']['writer']==w)) for w in('F1u','HC')},'tokens',sum(x['t_b'] for x in o),o[0]['sched'])
