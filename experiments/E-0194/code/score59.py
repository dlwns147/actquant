"""score59.py (= score58.py, arms of step 59, mk194s.py): end of the explanation, '.",' (go on to the solution) against '.\"' (comma missing), same text, by plan; share of HC - DB per band of layers; bootstrap over texts"""
import json,numpy as np
B='/SSD/actquant_rloop/E-0194/b/';A=('DB','DH3','GU','GD','A2','HD3','RU','RD','HC');V={};C={}
for a in A:
    for r in map(json.loads,open(B+f'ansR_{a}.jsonl')): m=r['meta'];assert r['gen'][-1]==m['tok'] and len(r['gen'])==r['t_b'];V[a,r['group'],m['tok']]=r['st'][-1][0];C[r['group']]=m['broken']
rg=np.random.default_rng(0);ci=lambda x:'[%.2f, %.2f]'%tuple(np.percentile(x,(2.5,97.5)))
for b,n in((0,'unselected right texts'),(1,'broken texts (picked for failing)')):
    K=[k for k in sorted(C) if C[k]==b];j=rg.integers(0,len(K),(10000,len(K)));o={a:np.array([V[a,k,10152]-V[a,k,1149] for k in K]) for a in A};p={a:100*np.exp([V[a,k,1149] for k in K]) for a in A};f=o['HC']-o['DB'];print('##',n,len(K),'HC - DB %.2f %s'%(f.mean(),ci(f[j].mean(1))))
    for a in A:
        z='HC' if a in('HD3','RU','RD') else 'DB';d=(o[a]-o[z])*(1 if z=='DB' else -1);print('  %-4s log-odds %.2f, P(comma missing) mean %.2f %% largest %.1f %%'%(a,o[a].mean(),p[a].mean(),p[a].max()),'' if a in('DB','HC') else '| band effect %+.2f %s, share %.2f %s; P moved by %+.2f %s points'%(d.mean(),ci(d[j].mean(1)),d.mean()/f.mean(),ci(d[j].mean(1)/f[j].mean(1)),(p[a]-p[z]).mean(),ci((p[a]-p[z])[j].mean(1))))
    x=o['A2']-o['HC'];print('  A2 - HC %+.2f %s'%(x.mean(),ci(x[j].mean(1))))
    for a,q in(('GU','DH3'),('GD','DH3')): x=o[a]-o['DB'];y=o[q]-o['DB'];print('  ',a,'share of',q,'%.2f %s'%(x.mean()/y.mean(),ci(x[j].mean(1)/y[j].mean(1))))
    for a in('RU','RD'): x=o['HC']-o[a];y=o['HC']-o['HD3'];print('  ',a,'share of HD3 %.2f %s'%(x.mean()/y.mean(),ci(x[j].mean(1)/y[j].mean(1))))
