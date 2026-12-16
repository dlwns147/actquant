"""p38: seed-batch split of paired plan gaps. cwd E-0128. usage: python3 code/ana_p38.py <dir with acc12/pu_*.jsonl> > results/p38/ana.txt"""
import json,sys,numpy as np,collections
d=sys.argv[1]
FILES={'D82':['D82','D82r','D82x'],'DG82':['DG82','DG82r','DG82x','DG82y'],'DW82':['DW82','DW82r','DW82x'],'JW82':['JW82','JW82r','JW82x'],
 'J72':['J72','J72r','J72x'],'JG72':['JG72','JG72r','JG72x'],'JW72':['JW72','JW72r','JW72x'],'G82':['G82','G82r'],'D93':['D93','D93r']}
A={}
for a,fs in FILES.items():
    R={}
    for f in fs:
        for l in open(f'{d}/acc12/pu_{f}.jsonl'):
            r=json.loads(l); R[(r['id'],r['k'])]=(r['value']*100,float(r['hit_cap']),r['n_gen'])
    A[a]=R
ids=sorted({k[0] for k in A['D82']}); assert len(ids)==120
def mat(a,j): return np.array([[A[a][(i,k)][j] if (i,k) in A[a] else np.nan for k in range(6)] for i in ids])
ACC={a:mat(a,0) for a in A}; CAP={a:mat(a,1)*100 for a in A}
se=lambda x:np.nanstd(x,ddof=1)/np.sqrt(np.sum(~np.isnan(x)))
print('## per arm per seed: acc % / cap % (120 items)')
for a in A: print(a.ljust(5),' '.join('s%d %5.1f/%4.1f'%(k,np.nanmean(ACC[a][:,k]),np.nanmean(CAP[a][:,k])) if not np.all(np.isnan(ACC[a][:,k])) else 's%d   -   '%k for k in range(6)))
PAIRS=[('DG82','DW82'),('JG72','JW72'),('D82','DW82'),('DG82','D82'),('JW82','DW82'),('J72','JW72'),('JG72','J72'),('JW82','D82')]
rng=np.random.default_rng(0)
def hetero(D,g1=(0,1,2,3),g2=(4,5),n=20000):
    # D: items x seeds paired diff (no nan). stat = group-mean diff; null = permute seed labels within item
    ok=[k for k in g1+g2 if not np.all(np.isnan(D[:,k]))]
    g1=[k for k in g1 if k in ok]; g2=[k for k in g2 if k in ok]
    if not g2: return None
    X=D[:,g1+g2]; s=lambda X:X[:,:len(g1)].mean()-X[:,len(g1):].mean()
    obs=s(X); c=0
    for _ in range(n):
        P=np.array([rng.permutation(r) for r in X]); c+= abs(s(P))>=abs(obs)
    # also between-seed variance of seed means
    ms=lambda X:np.var(X.mean(0),ddof=1)
    o2=ms(X); c2=0
    for _ in range(4000):
        P=np.array([rng.permutation(r) for r in X]); c2+= ms(P)>=o2
    return obs,(c+1)/(n+1),(c2+1)/4001
if 0: pass
for sc,title in ((ACC,'accuracy (pt)'),(CAP,'cap-hit rate (pt)')):
  print('\n## paired gap, %s; SE over items (cluster)'%title)
  for a,b in PAIRS:
    D=sc[a]-sc[b]
    row=[]
    for k in range(6):
        x=D[:,k]
        row.append('s%d %+6.2f±%.2f'%(k,np.nanmean(x),se(x)) if not np.all(np.isnan(x)) else 's%d     -'%k)
    def grp(ks):
        ks=[k for k in ks if not np.all(np.isnan(D[:,k]))]
        if not ks: return None
        im=np.nanmean(D[:,ks],1); return im.mean(),se(im)
    g1,g2,g3=grp((0,1,2,3)),grp((4,5)),grp(range(6))
    s=f'{a}-{b}: '+' | '.join(row)+'  || s0-3 %+.2f±%.2f'%g1+('  s4-5 %+.2f±%.2f'%g2 if g2 else '')+'  all %+.2f±%.2f'%g3
    if g2:
        # group diff SE: item-level
        i1=np.nanmean(D[:,:4],1); i2=np.nanmean(D[:,4:],1); dd=i2-i1
        s+='  | (4-5)-(0-3) %+.2f±%.2f'%(dd.mean(),se(dd))
        h=hetero(D); s+='  perm p(group)=%.4f p(var of 6 seed means)=%.4f'%(h[1],h[2])
    print(s)
# row-level variance explanation for DG82-DW82
print('\n## DG82-DW82 variance decomposition')
D=ACC['DG82']-ACC['DW82']
print('row SD %.1f; item-mean SD (6 seeds) %.1f; within-item seed SD %.1f'%(D.std(ddof=1),np.mean(D,1).std(ddof=1),np.sqrt(np.mean(np.var(D,1,ddof=1)))))
print('expected SE of a 2-seed group mean (items clustered, seed noise only) %.2f ; 4-seed %.2f ; of difference of groups %.2f'%(
  np.sqrt(np.mean(np.var(D,1,ddof=1))/2/120),np.sqrt(np.mean(np.var(D,1,ddof=1))/4/120),np.sqrt(np.mean(np.var(D,1,ddof=1))*(1/2+1/4)/120)))
# cap structure
print('\n## cap rows: item-driven or seed-driven? (cap = hit_cap, 6 seeds)')
C={a:(CAP[a]>0).astype(float) for a in ('DG82','DW82','D82','JW82','JG72','JW72','J72')}
for a in ('DG82','DW82','D82'):
    c=C[a]; n=c.sum(1); p=c.mean()
    # dispersion: var of per-item cap count vs binomial(6,p)
    print(a,'cap rate %.3f; items capped in >=3/6: %d, >=1: %d, 6/6: %d, 0/6: %d; var of count %.2f vs binomial %.2f (ratio %.2f)'%(p,(n>=3).sum(),(n>=1).sum(),(n==6).sum(),(n==0).sum(),n.var(ddof=1),6*p*(1-p),n.var(ddof=1)/(6*p*(1-p))))
    # ICC-ish: corr of cap between seeds 0-3 mean and 4-5 mean across items
    print('   item-level corr cap rate seeds0-3 vs seeds4-5: %.2f'%np.corrcoef(c[:,:4].mean(1),c[:,4:].mean(1))[0,1])
sets={a:set(np.array(ids)[C[a].sum(1)>=3]) for a in ('DG82','DW82','D82')}
for a,b in (('DG82','DW82'),('DG82','D82'),('D82','DW82')):
    print(f'overlap of >=3/6-capped items {a} vs {b}: {len(sets[a]&sets[b])} (|{a}|={len(sets[a])}, |{b}|={len(sets[b])}, union {len(sets[a]|sets[b])})')
dg,dw=C['DG82'],C['DW82']
extra=(dw-dg)  # +1 DW capped only, -1 DG capped only
print('DW-only cap rows per seed:',[int((extra[:,k]>0).sum()) for k in range(6)],' DG-only:',[int((extra[:,k]<0).sum()) for k in range(6)],' both:',[int(((dw[:,k]>0)&(dg[:,k]>0)).sum()) for k in range(6)])
tot=extra.sum(1) # per item net extra cap rows over 6 seeds
print('net DW-DG cap rows over 6 seeds: %d; items with net>0: %d, net<0: %d, net=0: %d'%(tot.sum(),(tot>0).sum(),(tot<0).sum(),(tot==0).sum()))
top=np.argsort(-tot)[:10]; print('top-10 items by net extra DW cap rows account for %d of %d rows'%(tot[top].sum(),tot.sum()))
# per seed groups: net extra cap rows by items persistent (>=3 of 6 in either plan) vs not
pers=np.array([(i in sets['DG82'] or i in sets['DW82']) for i in ids])
for nm,m in (('items capped >=3/6 in either plan',pers),('other items',~pers)):
    print(nm,'n=%d'%m.sum(),'net extra DW cap rows: seeds0-3 %d, seeds4-5 %d (per-item-seed rate %.3f vs %.3f)'%(extra[m][:,:4].sum(),extra[m][:,4:].sum(),extra[m][:,:4].mean(),extra[m][:,4:].mean()))
    D2=(ACC['DG82']-ACC['DW82'])[m]; print('   acc gap on these items: s0-3 %+.2f s4-5 %+.2f'%(D2[:,:4].mean(),D2[:,4:].mean()))
# leave-item-set: per-seed gap excluding persistent items
print('\n## per-arm shift seeds4-5 minus seeds0-3 (acc pt, item-cluster SE; cap pt)')
for a in A:
    if np.all(np.isnan(ACC[a][:,4])): continue
    x=np.nanmean(ACC[a][:,4:],1)-np.nanmean(ACC[a][:,:4],1); c=np.nanmean(CAP[a][:,4:],1)-np.nanmean(CAP[a][:,:4],1)
    print(a.ljust(5),'s0-3 %.1f s4-5 %.1f shift %+.2f±%.2f  cap shift %+.2f±%.2f'%(np.nanmean(ACC[a][:,:4]),np.nanmean(ACC[a][:,4:]),x.mean(),se(x),c.mean(),se(c)))
