"""mk194g.py: step 49 specs. ZebraLogic items that HC had right and DBX (DB7v) finished with an answer that does not parse; that arm's own text up to </think>, then free, 4 new seeds. DBX codec: DB (goes on), DBE (exact writes in all layers from the first answer token, no added loss from there on); HC codec from the first token: HCW. Matched: items both right, nearest thinking length, same text source. -> E-0191/specs/ansG_{DBX_0,DBX_1,HC_0}.json"""
import json,collections
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;d=lambda f:{w['id']:w for w in map(json.loads,open(f))};B=R+'E-0194/b/';P={a:d(B+f'results/pu_{a}_zebra.jsonl') for a in('HC','DBX','DB7v')};S={r['group']:r for k in range(8) for r in json.load(open(R+f'E-0191/specs/bDBX_{k:02d}.json'))['rows']};Q=collections.defaultdict(list);n=0;U=[]
for a in('DBX','DB7v'):
    G={r['group']:r['gen'] for k in range(8) for r in map(json.loads,open(B+f'{a}_{k:02d}.jsonl'))};A=P[a];cut=lambda k:G[k].index(TE)+1 if TE in G[k] else None;ok=lambda k:k in A and not A[k]['hit_cap'] and cut(k)
    F=[k for k in sorted(A) if ok(k) and A[k]['value']<1 and not A[k]['parsed'] and P['HC'][k]['value']==1];O=[k for k in sorted(A) if ok(k) and A[k]['value']==1 and P['HC'][k]['value']==1];M=[]
    for k in F: M.append(min((o for o in O if o not in M),key=lambda o:abs(cut(o)-cut(k))))
    print(a,'broken',len(F),'thinking',sorted(cut(k) for k in F),'matched',sorted(cut(k) for k in M));U+=F
    for i,k in enumerate(F+M):
        t=cut(k);x=S[k];n+=1
        for s in range(4):
            for arm,sp in(('DB','DBX'),('DBE','DBX'),('HCW','HC')):
                q=dict(rid=f'{k}_{a}_{arm}_{s}',group=k,prompt_ids=x['prompt_ids'],hist=G[k][:t],t_b=t,kind='Q',klref=None,actions=[],after='free',seed=494900+10*n+s,n_end=t+3000,sched=[[1,['rsr']]]+([[t,['stopq@'+','.join(map(str,range(24)))]]] if arm=='DBE' else []),meta=dict(task='zebra',arm=arm,src=a,k=s,cohort='fail' if i<len(F) else 'ok',gold=x['meta']['gold'],res='DBX',gate=int(arm=='DBE')));Q['HC_0' if sp=='HC' else f'DBX_{s%2}'].append(q)
for z,q in Q.items(): json.dump(dict(plan='HX1017' if z[0]=='H' else 'DB7',rows=q),open(R+f'E-0191/specs/ansG_{z}.json','w'));print(z,len(q),'longest',max(x['n_end'] for x in q))
print('items broken in both',len(U)-len(set(U)),'meta.res of DBX rows',{r['meta'].get('res') for r in S.values()},{r['meta'].get('gate') for r in S.values()})
