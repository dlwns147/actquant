"""read158.py [--dir B] (host, numpy only): measured damage of whole schedules, specs f158s_XX of sched158.py. Frozen before any f158s output (plan.md 157b AMENDED (1))
 damage of a text and schedule = sum S(u) KL(R || schedule) / sum S(u) over its written tokens u, as read157.py; of a schedule = mean over texts
 ABLATION (amended 12-27 18:02, before any output): SEARCH / JLg, gradual state last, a point of our own search space and no gate. INTERLEAVING PAYS if the ratio of means has its 95 % interval below 1 (10,000 draws of texts, paired); STATE LAST IS BETTER if above 1; else NOT SHOWN: no claim that interleaving pays at this cap, the simpler schedule is used.
 Two caps are read, so the 97.5 % interval stands beside it.  JLp, if its rows were run: state last with the KV blocks by price too; SEARCH / JLp = the moment of the state alone, without the choice of KV blocks
 Beside it: SEARCH, GREEDY, JLg against every other row; all 32 texts (cap A only; 16 of them gave the prices); forecast ratios. The 16 are withheld fork measurements, not unseen texts"""
import os,sys,glob,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,price159 as PR
ARM_=('SEARCH','GREEDY','JLg','JL','JK','RANDOM')
def load(R,B):
    S=PR.surv(H=8192,scale=12288);o={};f0={}
    for s in sorted(glob.glob(os.path.join(R,'f158s_*.json'))):
        q=os.path.join(B,os.path.basename(s)[:-5]+'.jsonl.r157.npz');X=json.load(open(s))['rows']
        if not os.path.exists(q):
            if X[0]['meta']['role']=='test': raise SystemExit(f'not complete: {q}')
            print('missing, fit texts are left out:',q);return {k:v for k,v in o.items() if k[0]=='test'},f0
        z=np.load(q);assert z['rids'].tolist()==[x['rid'] for x in X]
        for i,x in enumerate(X):
            p,n=len(x['prompt_ids']),x['n_end'];k=z['kl'][i,p-1:p-1+n].astype(float);w=S[:n];assert np.isfinite(k).all()
            if x['meta']['arm']=='R': assert not k.any();continue
            a,c=x['meta']['arm'].split('.');o.setdefault((x['meta']['role'],c),{}).setdefault(x['group'],{})[a]=(k*w).sum()/w.sum();f0.setdefault((x['meta']['role'],c),{}).setdefault(x['group'],{})[a]=x['meta']['forecast']
    return o,f0
def read(R,B,nb=10000):
    o,f0=load(R,B);ARM=ARM_+(('JLp',) if 'JLp' in next(iter(o['test','A'].values())) else ());both=[('test',c) for c in'AB' if ('test',c) in o]+([('all','A')] if ('fit','A') in o else []);res={}
    for role,c in both:
        g=lambda O:{**O['test',c],**(O['fit',c] if role=='all' else {})};D,Y=g(o),g(f0);n=len(D);assert n==(16 if role=='test' else 32) and all(set(v)==set(ARM) for v in D.values());X=np.array([[v[a] for a in ARM] for v in D.values()]);fc=np.array([[v[a] for a in ARM] for v in Y.values()]).mean(0)
        ix=np.random.default_rng(158).integers(0,n,(nb,n));m=X.mean(0);b=X[ix].mean(1);r={};print(f"\n{'16 WITHHELD TEXTS (primary)' if role=='test' else 'all 32 texts (beside it; half of them gave the prices)'}, cap {c}{' = N8 scaled' if c=='A' else ' = chosen from the prices'}\n  damage x 1,000: "+'  '.join(f'{a} {1e3*v:.3f} [{1e3*l:.3f}, {1e3*u:.3f}]' for a,v,l,u in zip(ARM,m,*np.percentile(b,(2.5,97.5),axis=0))))
        for i in range(3):
            for j,a in enumerate(ARM):
                if i!=j: q=b[:,i]/b[:,j];l,u=np.percentile(q,(2.5,97.5));r[ARM[i],a]=(m[i]/m[j],l,u);print(f'  {ARM[i]:6} / {a:6} {m[i]/m[j]:.3f} [{l:.3f}, {u:.3f}], lower in {int((X[:,i]<X[:,j]).sum())} of {n} texts; forecast {fc[i]/fc[j]:.3f}'+(f'; 97.5 % interval [{np.percentile(q,1.25):.3f}, {np.percentile(q,98.75):.3f}]' if (i,a)==(0,'JLg') else ''))
        l,u=r['SEARCH','JLg'][1:];r['WIN']=bool(u<1);r['forecast']={a:fc[0]/v for a,v in zip(ARM,fc)};r['forecast_measured']={a:m[0]/v for a,v in zip(ARM,m)};print('  '+('ABLATION' if role=='test' else 'ablation, all 32 texts,')+f' cap {c}: SEARCH against gradual state last: '+('INTERLEAVING PAYS' if u<1 else 'STATE LAST IS BETTER' if l>1 else 'NOT SHOWN, the simpler schedule is used'));res[role,c]=r
    return res
if __name__=='__main__': v=sys.argv[1:];read(F.R,v[v.index('--dir')+1] if '--dir' in v else PR.D+'b/')
