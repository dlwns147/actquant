"""curve80.py: step 80, post hoc: survival of unfinished texts and pace, A2F / A2P / A2u / HC / original, puzzles by houses and maths; share right and finished at every 1K-2K tokens, quantiles, and the paired speed-up by how long HC needs (HC seed split: class from one seed, read on the other). Host"""
import os,sys
f=os.path.dirname(os.path.abspath(__file__))+'/score82.py';s=open(f).read();sys.argv=['x','read'];exec(s[:s.index("print('events")].replace('__file__',repr(f)))
from collections import defaultdict
H={r['id']:len(r['gold']['rows']) for r in map(json.loads,open(A+'E-0187/results/rows_EE_zebra.jsonl'))}
Ts=(1024,2048,3072,4096,5120,6144,7168,8192,10240,12288,14336,16384)
for nm,K in(('maths',[k for k in I0 if k[0]=='math']),('2-4 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]<5]),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    print('##',nm,len(K),'right and finished by',Ts)
    for a,z in P.items(): print('  %-9s'%a,' '.join('%5.1f'%(100*np.mean([[g[k][1]<=T and g[k][2] for k in K] for g in z])) for T in Ts),'| finished wrong at cap %.1f, cut %.1f'%(100*np.mean([[g[k][1]<10**6 and not g[k][2] for k in K] for g in z]),100*np.mean([[g[k][1]>=10**6 for k in K] for g in z])))
    # classes by HC's length in seed j, read on seed 1-j: hazard ratio-ish: median log length ratio capped at 16384
    cl=lambda x:np.log(min(x,16384))
    for lo,hi in((0,2048),(2048,4096),(4096,8192),(8192,10**7)):
        o=defaultdict(list)
        for k in K:
            for j in(0,1):
                if lo<P['HC'][j][k][1]<=hi:
                    for a in('A2F','A2P','A2u','original'): o[a].append(cl(P[a][1-j][k][1])-cl(P['HC'][1-j][k][1]))
        if o: print('   HC other-seed length %d-%d (n %d): length / HC'%(lo,min(hi,16384),len(o['A2F'])),' '.join('%s %.2f'%(a,np.exp(np.mean(x))) for a,x in o.items()))
