"""curve404.py (host; p197, post hoc): step 404 by task and common token horizon. Right (%) among texts ended within h new tokens; gaps with item bootstrap 95 %. H5 = the fixed 5-bit arm's own limit (median)"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
R=lambda c,a:json.load(open(B+f'{c}50{a}.json'))['rows']
for c,n,H in(('u','8K',(4000,6000,7000,8000,9000,10000,11000,12288)),('r','4K',(1500,2500,3000,3500,4000,4500,5120))):
    A={'Og':[R(c,'Og')]+([R(c,'Ov')] if c=='u' else []),'Oj':[R(c,'Oj')],'Ol':[R(c,'Ol')],'fix5':[R(c,'Oc' if c=='u' else 'O5')]};J=sorted({i[:-2] for i in A['Oj'][0]});T=np.array([A['Oj'][0][j+'#1']['task'] for j in J])
    print(n,'fixed 5 limit, tokens',np.percentile([x['n'] for x in A['fix5'][0].values() if x['full']],(5,50,95)).astype(int),'cut full %',{a:round(100*np.mean([bool(x['full']) for w in v for x in w.values()]),1) for a,v in A.items()})
    for t in('all','math','zebra'):
        k=np.ones(len(J),bool) if t=='all' else T==t;I=g.integers(k.sum(),size=(10000,k.sum()))
        for h in H:
            m={a:100*np.array([np.mean([w[j+s]['right']*(w[j+s]['n']<=h) for w in v for s in('#1','#2')]) for j in J])[k] for a,v in A.items()}
            f=lambda d:'%+5.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[I].mean(1),(2.5,97.5)))
            print(f'  {t:5} n={k.sum()} h={h:6}',' '.join(f'{a} {x.mean():.1f}' for a,x in m.items()),'| Og-Ol',f(m['Og']-m['Ol']),'| Og-Oj',f(m['Og']-m['Oj']))
