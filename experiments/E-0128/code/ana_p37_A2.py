"""p37 A (paired by item x seed k, all seeds present for both plans). cwd E-0128."""
import json, numpy as np, collections
d='results/p37/acc12'
def load(files):
    R={}
    for f in files:
        for l in open(f'{d}/pu_{f}.jsonl'):
            r=json.loads(l); R[(r['id'],r['k'])]=(r['value']*100,float(r['hit_cap']),r['n_gen'])
    return R
P={'DG82':load(['DG82','DG82r','DG82x','DG82y']),'DW82':load(['DW82','DW82r','DW82x']),'D82':load(['D82','D82r','D82x'])}
se=lambda x:x.std(ddof=1)/len(x)**.5
for sset,nm in (({0,1,2,3},'seeds0-3'),({4,5},'seeds4-5'),({0,1,2,3,4,5},'seeds0-5')):
    keys=sorted(k for k in P['DG82'] if k[1] in sset and k in P['DW82'])
    ids=sorted({k[0] for k in keys})
    g=np.array([P['DG82'][k][0]-P['DW82'][k][0] for k in keys])
    # item-level paired SE (cluster over items)
    byi=collections.defaultdict(list)
    for k,x in zip(keys,g): byi[k[0]].append(x)
    im=np.array([np.mean(byi[i]) for i in ids])
    print(nm,'rows',len(keys),'DG %.1f DW %.1f gap %.2f ± %.2f (item-cluster SE)'%(np.mean([P['DG82'][k][0] for k in keys]),np.mean([P['DW82'][k][0] for k in keys]),im.mean(),se(im)),
      'cap DG %.1f DW %.1f'%(100*np.mean([P['DG82'][k][1] for k in keys]),100*np.mean([P['DW82'][k][1] for k in keys])))
    dc=np.array([P['DG82'][k][1] for k in keys]);wc=np.array([P['DW82'][k][1] for k in keys])
    tot=g.sum()
    for lab,m in (('cap in either',(dc+wc)>0),('only DW cap',(wc>0)&(dc==0)),('only DG cap',(dc>0)&(wc==0)),('both cap',(dc>0)&(wc>0)),('neither cap',(dc+wc)==0)):
        print('   ',lab,'n=%d'%m.sum(),'gap-sum %.0f (%.0f%% of total %.0f)'%(g[m].sum(),100*g[m].sum()/tot,tot))
# per-seed
for k in range(6):
    ks=[x for x in P['DG82'] if x[1]==k and x in P['DW82']]
    print('seed',k,'DG %.1f DW %.1f'%(np.mean([P['DG82'][x][0] for x in ks]),np.mean([P['DW82'][x][0] for x in ks])), 'D82 %.1f'%np.mean([P['D82'][x][0] for x in ks if x in P['D82']] or [np.nan]))
# terciles, all 6 seeds
keys=sorted(k for k in P['DG82'] if k in P['DW82'])
L=collections.defaultdict(list)
for k in P['D82']: L[k[0]].append(P['D82'][k][2])
ids=sorted({k[0] for k in keys}); Lm={i:np.mean(L[i]) for i in ids}; q=np.quantile(list(Lm.values()),[1/3,2/3])
for tl in range(3):
    ii={i for i in ids if np.digitize(Lm[i],q)==tl}; ks=[k for k in keys if k[0] in ii]
    byi=collections.defaultdict(list)
    for k in ks: byi[k[0]].append(P['DG82'][k][0]-P['DW82'][k][0])
    im=np.array([np.mean(v) for v in byi.values()])
    print('tercile',tl,'n items',len(ii),'gap %.1f ± %.1f'%(im.mean(),se(im)),'cap DG %.1f DW %.1f'%(100*np.mean([P['DG82'][k][1] for k in ks]),100*np.mean([P['DW82'][k][1] for k in ks])))
