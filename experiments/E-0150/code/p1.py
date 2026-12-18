import json,numpy as np,itertools,sys
from scipy import stats
R='/SSD/actquant_rloop/work/rloop/experiments/E-0128/results/p8/'
ix=json.load(open(R+'plans/index.json'))
a0=json.load(open(R+'cells/A0_m0_s128.json'));b=np.array(a0['per_item_whole'])
rng=np.random.default_rng(0)
rows=[]
for k,v in ix.items():
    if v['fam']!='joint' or 'picked' not in v: continue
    c=json.load(open(R+f'cells/PLAN_{k}_m1000_s128.json'));x=np.array(c['per_item_whole'])
    d=x-b; rows.append(dict(id=k,L=v['picked'][0][0],MB=v['picked'][0][1],pred=v['cost'],meas=d.mean(),se=d.std(ddof=1)/np.sqrt(len(d)),d=d,multi=len(v['picked'])>1))
rows=[r for r in rows if not r['multi']]
print(len(rows))
def sp(p,m):
    if len(p)<4: return (np.nan,)*3
    r=stats.spearmanr(p,m)[0];n=len(p);bs=[]
    for _ in range(2000):
        i=rng.integers(0,n,n)
        if len(set(p[i]))<2 or len(set(m[i]))<2: continue
        bs.append(stats.spearmanr(p[i],m[i])[0])
    return r,*np.percentile(bs,[2.5,97.5])
def pair(rs):
    ok=tie=n=0
    for a,c in itertools.combinations(rs,2):
        dd=a['d']-c['d']; se=dd.std(ddof=1)/np.sqrt(len(dd))
        if abs(dd.mean())<2*se or a['pred']==c['pred']: tie+=1;continue
        n+=1; ok+= (a['pred']<c['pred'])==(a['meas']<c['meas'])
    lo,hi=(stats.binomtest(ok,n).proportion_ci(method='exact') if n else (np.nan,np.nan))
    return ok,n,tie,lo,hi
def cal(rs):
    rs=[r for r in rs if r['meas']>2*r['se'] and r['pred']>0]
    if len(rs)<4: return np.nan,np.nan,len(rs)
    lp=np.log([r['pred'] for r in rs]);lm=np.log([r['meas'] for r in rs])
    return np.polyfit(lp,lm,1)[0],float(np.exp(np.median(lp-lm))),len(rs)
regs={'all (n)':rows,'L=2K':[r for r in rows if r['L']==2048],'L=4K':[r for r in rows if r['L']==4096],'L=8K':[r for r in rows if r['L']==8192],'L=16K':[r for r in rows if r['L']==16384],
 'meas excess > 2SE (resolved)':[r for r in rows if r['meas']>2*r['se']],'low mem <60MB':[r for r in rows if r['MB']<60],'high mem >=60MB':[r for r in rows if r['MB']>=60]}
out=[]
for nm,rs in regs.items():
    p=np.array([r['pred'] for r in rs]);m=np.array([r['meas'] for r in rs])
    s=sp(p,m);pp=pair(rs);c=cal(rs)
    out.append((nm,len(rs),s,pp,c))
    print(nm,len(rs),'rho %.2f [%.2f,%.2f]'%s,'sign %d/%d ties %d CI [%.2f,%.2f]'%pp,'slope %.2f over-pred x%.2f n=%d'%c)
# worst
for r in rows: r['err']=abs(np.log10(max(r['pred'],1e-9)/max(r['meas'],1e-9)))
print('worst (log-ratio):')
for r in sorted(rows,key=lambda r:-r['err'])[:5]: print(r['id'],r['L'],r['MB'],'pred %.3g meas %.3g se %.2g'%(r['pred']*1e3,r['meas']*1e3,r['se']*1e3))
# pairwise worst
pw=[]
for a,c in itertools.combinations(rows,2):
    dd=a['d']-c['d'];se=dd.std(ddof=1)/np.sqrt(len(dd))
    if abs(dd.mean())>=2*se and a['pred']!=c['pred'] and (a['pred']<c['pred'])!=(a['meas']<c['meas']): pw.append((abs(dd.mean())/se,a['id'],a['L'],a['MB'],c['id'],c['L'],c['MB'],a['pred']*1e3,c['pred']*1e3,a['meas']*1e3,c['meas']*1e3))
print('wrong pairs',len(pw))
for t in sorted(pw,reverse=True)[:5]: print(t)
json.dump([dict(id=r['id'],L=r['L'],MB=r['MB'],pred=r['pred'],meas=r['meas'],se=r['se']) for r in rows],open('results/p1_dp_pairs.json','w'))
