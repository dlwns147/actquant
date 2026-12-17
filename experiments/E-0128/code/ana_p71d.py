import json, numpy as np, collections
A=['P69H7','P52DB7','P69HG7','P69H9','P52DB9','P69HG9']; D={}
for a in A:
    D[a]=[json.loads(l) for l in open(f'results/p71/pu/{a}.jsonl')]
    r=D[a]; v=np.array([x['value'] for x in r]); cap=np.array([x['hit_cap'] for x in r]); g=np.array([x['n_gen'] for x in r])
    ids=sorted({x['id'] for x in r}); ks=sorted({x['k'] for x in r})
    print(a,'rows',len(r),'items',len(ids),'seeds',len(ks),'acc %.3f'%v.mean(),'cap %.3f'%cap.mean(),'ngen mean %.0f median %.0f'%(g.mean(),np.median(g)),'ngen|wrong %.0f |right %.0f'%(g[v<1].mean(),g[v>=1].mean()), 'wrong&cap frac of wrong %.2f'%(cap[v<1].mean()))
# per-item accuracy
def peritem(a):
    d=collections.defaultdict(list)
    for x in D[a]: d[x['id']].append(x['value'])
    return {k:np.mean(v) for k,v in d.items()}
P={a:peritem(a) for a in A}; ids=sorted(P['P69H7'])
for b in ('P52DB7','P69HG7'):
    d=np.array([P[b][i]-P['P69H7'][i] for i in ids]); print('item acc %s-H7: mean %.3f; items better %d worse %d same %d; top flips'%(b,d.mean(),(d>0).sum(),(d<0).sum(),(d==0).sum()))
    o=np.argsort(-d)[:5]; print('  ',[(ids[i].split('|',1)[1],round(P['P69H7'][ids[i]],2),round(P[b][ids[i]],2)) for i in o])
    t=np.array([P['P69H7'][i] for i in ids]); print('  by H7 acc==0 items: n',(t==0).sum(), 'of which',b,'acc>0.5:',sum(P[b][i]>0.5 for i in ids if P['P69H7'][i]==0))
# repetition proxy: fraction of generations which end non-stop; pm gen_ids not loaded here
