"""rep194.py LAW [long|short ...]: step 6b. exact (ZERO) against LAW on the same forced texts. st[i] = (log p of gen[i+1], log p(</think>), log p(end), entropy, kl). Close hazard per text = sum p(</think>) over thinking tokens in windows; gold log-probability after the opened box; prompt bootstrap"""
import json,sys,numpy as np
from multiprocessing import Pool
D='/SSD/actquant_rloop/E-0191/';LAW=sys.argv[1];K=sys.argv[2:] or ['long'];TE=248069;ED=[0,512,1024,2048,4096,8192]
def load(x):
    k,a=x;S={r['rid']:r['meta'] for r in json.load(open(D+f'specs/p_{k}.json'))['rows']};o={}
    for l in open(D+f'out/f/p_{k}_{a}.jsonl'):
        r=json.loads(l);m=S[r['rid']];s=np.array(r['st'],float);n=m['think'] if m['think'] else len(r['gen']);t=r['t_b'];P=len(r['prompt_ids']);th=s[:max(n-(0 if m['closed'] else 0),1)]
        g=float(s[t-m['ngold']-1:t-1,0].sum()) if m['ngold'] else np.nan;o[r['rid']]=dict(group=r['group'],T=m['T'],closed=m['closed'],n=n,lp=th[:,0],te=th[:,1],ent=th[:,3],gold=g,box=float(s[t-m['ngold']-1,0]) if m['ngold'] else np.nan)
    return k,a,o
def sav(_):
    o={}
    for l in open('/SSD/actquant_rloop/E-0190/out/d/EE_0.jsonl'):
        r=json.loads(l);o[r['group']]=np.array([s[0] for s in r['st']],float)
    return o
if __name__=='__main__':
    with Pool(5) as p: a=p.map_async(load,[(k,l) for k in K for l in('ZERO',LAW)],1);b=p.apply_async(sav,(0,));Z={(k,l):o for k,l,o in a.get()};EE=b.get()
    rng=np.random.default_rng(0)
    for k in K:
        E,L=Z[k,'ZERO'],Z[k,LAW];R=sorted(E);d=[np.median(abs(E[r]['lp'][:-1]-EE[E[r]['group']][:len(E[r]['lp'])-1])) for r in R if len(E[r]['lp'])>2];print(k,'rows',len(R),'| replay check: exact replayed against saved, median |difference|: median row',np.median(d).round(4),'worst row',np.max(d).round(4))
        if k=='long':
            j=rng.integers(0,len(R),(4000,len(R)))
            for lo,hi in list(zip(ED[:-1],ED[1:]))+[(2048,8192),(0,8192)]:
                h=lambda Q:np.array([np.exp(Q[r]['te'][lo:hi]).sum() for r in R]);e,f=h(E),h(L);q=f[j].sum(1)/e[j].sum(1);x=np.concatenate([L[r]['te'][lo:hi]-E[r]['te'][lo:hi] for r in R]);print(f'  tokens {lo}-{hi}: close hazard per text exact {e.mean():.4f} {LAW} {f.mean():.4f} ratio {f.sum()/e.sum():.2f} [{np.percentile(q,2.5):.2f}, {np.percentile(q,97.5):.2f}] | mean change of log p(close) {x.mean():+.3f} nat, texts up {np.mean(f>e):.2f} | largest share of one text {(e/e.sum()).max():.2f}')
            c=[r for r in R if E[r]['closed']];print('  at the token where exact closed: log p(close)',round(np.mean([E[r]['te'][-1] for r in c]),2),'->',round(np.mean([L[r]['te'][-1] for r in c]),2),'n',len(c))
            x=np.concatenate([L[r]['lp']-E[r]['lp'] for r in R]);print('  mean change of log p of exact\'s own token',x.mean().round(4),'| entropy change',np.concatenate([L[r]['ent']-E[r]['ent'] for r in R]).mean().round(4))
        for T in sorted({E[r]['T'] for r in R}):
            Q=[r for r in R if E[r]['T']==T and not E[r]['closed']]
            if Q: x=np.array([L[r]['gold']-E[r]['gold'] for r in Q]);j=rng.integers(0,len(Q),(4000,len(Q)));e=np.array([E[r]['gold'] for r in Q]);print(f'  gold answer after a close at {T}: n {len(Q)} exact median log p {np.median(e):.2f}, share > -1 {np.mean(e>-1):.2f} -> {np.mean([L[r]["gold"]>-1 for r in Q]):.2f} | change mean {x.mean():+.3f} [{np.percentile(x[j].mean(1),2.5):+.3f}, {np.percentile(x[j].mean(1),97.5):+.3f}] median {np.median(x):+.3f}')
