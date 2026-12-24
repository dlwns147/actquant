"""mk194f1.py: step 43 specs (after E-0190 mkans190.py): F1 histories to </think>, then free with F1's writes or exact ones. -> E-0191/specs/ansF1_{0,1}.json, plan F1"""
import json,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;d=lambda f:{w['id']:w for w in map(json.loads,open(f))}
P=d(R+'E-0194/b/results/pu_F1_zebra.jsonl');H=d(R+'E-0190/results/s2/pu_RSR_zebra.jsonl');S={r['group']:r for k in range(8) for r in json.load(open(R+f'E-0191/specs/bF1_{k:02d}.json'))['rows']};G={};
for k in range(8):
    for l in open(R+f'E-0194/b/F1_{k:02d}.jsonl'):
        r=json.loads(l)
        if r['group'] in P: G[r['group']]=r['gen']
cut=lambda g:g.index(TE)+1 if TE in g else None
ok=lambda k:not P[k]['hit_cap'] and cut(G[k]) and cut(G[k])<=9000
F=[k for k in sorted(P) if P[k]['value']<1 and H[k]['value']==1 and ok(k)];O=[k for k in sorted(P) if P[k]['value']==1 and ok(k)];M=[]
for k in F: M.append(min((o for o in O if o not in M),key=lambda o:abs(cut(G[o])-cut(G[k]))))
AR=dict(R0=None,ALL=','.join(map(str,range(24))),L10_17=','.join(map(str,range(10,18))));Q=[[],[]]
for n,k in enumerate(F+M):
    t=cut(G[k]);x=S[k]
    for a,l in AR.items():
        for s in(0,1): Q[(n%len(F)+s)%2].append(dict(rid=f'{k}_{a}_{s}',group=k,prompt_ids=x['prompt_ids'],hist=G[k][:t],t_b=t,kind='Q',klref=None,actions=[],after='free',seed=194300+10*n+s,n_end=t+3000,sched=[[1,x['actions'] or ['rsr']]]+([[t,['stopq@'+l]]] if l else []),meta=dict(task='zebra',arm=a,k=s,cohort='fail' if n<len(F) else 'ok',gold=x['meta']['gold'])))
for i in(0,1): json.dump(dict(plan='F1',rows=Q[i]),open(R+f'E-0191/specs/ansF1_{i}.json','w'))
x=S[F[0]];print('lost',len(F),'matched',len(M),'rows',[len(q) for q in Q],'thinking',np.percentile([cut(G[k]) for k in F],(0,50,100)),'spec keys',list(x),x['actions'],x.get('sched'),x['meta'].keys())
