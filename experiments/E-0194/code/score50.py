"""score50.py: step 50 (mk194h.py): log-odds of the comma token '.",' against the bare '.\"' at the end of the explanation, same text, by arm; P(bare) = its probability; item bootstrap"""
import json,numpy as np
B='/SSD/actquant_rloop/E-0194/b/';V={};C={}
for z in('DB','EG','HC'):
    for r in map(json.loads,open(B+f'ansH_{z}.jsonl')):
        m=r['meta'];assert r['gen'][-1]==m['tok'] and len(r['gen'])==r['t_b'],r['rid'];V[r['group'],m['arm'],m['tok']]=r['st'][-1][0];C[r['group']]=m['broken']
rg=np.random.default_rng(0);A=('DB','DBG','DBE','HCW')
for b,n in((0,'unselected right texts'),(1,'broken texts')):
    K=[k for k in sorted(C) if C[k]==b];o={a:np.array([V[k,a,10152]-V[k,a,1149] for k in K]) for a in A};p={a:100*np.exp([V[k,a,1149] for k in K]) for a in A};j=rg.integers(0,len(K),(10000,len(K)));print('##',n,len(K))
    for a in A: print('  ',a,'log-odds mean %.2f percentiles 10 50 90 %s'%(o[a].mean(),np.percentile(o[a],(10,50,90)).round(2).tolist()),'P(bare) mean %.2f %% median %.2f %% largest %.1f %%'%(p[a].mean(),np.median(p[a]),p[a].max()),'texts with log-odds < 2:',int((o[a]<2).sum()))
    for x,y in(('DBE','DB'),('HCW','DB'),('DBG','DB'),('HCW','DBE')):
        d=o[x]-o[y];q=p[x]-p[y];print('     %s - %s log-odds %+.2f [%.2f, %.2f]  P(bare) %+.2f [%.2f, %.2f] points, higher odds in %.0f %% of texts'%(x,y,d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)),q.mean(),*np.percentile(q[j].mean(1),(2.5,97.5)),100*(d>0).mean()))
