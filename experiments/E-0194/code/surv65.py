"""surv65.py: descriptive, no grade. Never-used items: when does the thinking close (</think> 248069 or end rule) under HX, HC, F1u; loops in unclosed tails; paired by item"""
import json,zlib,numpy as np
B='/SSD/actquant_rloop/E-0194/b/';C=248069;V={}
for a in('HX','HC','F1u'):
    V[a]={}
    for k in [f'{i:02d}' for i in range(7)]+[f'm{i}' for i in range(4)]:
        for r in map(json.loads,open(f'{B}bfz_{a}_{k}.jsonl')):
            g=r['gen'];c=C in g;n=g.index(C) if c else len(g);t=g[-2048:]
            # share of 8-grams of the last 2,048 tokens that already occurred in that tail
            q=[tuple(t[i:i+8]) for i in range(len(t)-7)];V[a][r['group']]=(k[0]=='m',c,n,1-len(set(q))/max(1,len(q)),len(g))
I=sorted(V['HX']);assert all(sorted(V[a])==I for a in V);rg=np.random.default_rng(0)
for m,t in((True,'maths'),(False,'puzzles')):
    J=[i for i in I if V['HX'][i][0]==m];j=rg.integers(0,len(J),(5000,len(J)));print('##',t,len(J))
    for L in(1024,2048,4096,6144,8192,10240,12288,14336,16384):
        x={a:np.array([V[a][i][1] and V[a][i][2]<=L for i in J])*100. for a in V};d=x['F1u']-x['HC'];print(f'  closed by {L:5d}:',' '.join('%s %.1f'%(a,x[a].mean()) for a in x),'| F1u - HC %+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
    for a in V:
        u=[V[a][i] for i in J if not V[a][i][1]];print('  ',a,'unclosed',len(u),'ended early without close',sum(z[4]<15000 for z in u),'tail repeats > half:',sum(z[3]>.5 for z in u),'median repeat share %.2f'%np.median([z[3] for z in u]),'| median length where all close',int(np.median([V[a][i][2] for i in J if all(V[b][i][1] for b in V)])))
    o=[(V['F1u'][i][1],V['HC'][i][1]) for i in J];print('   both closed',o.count((True,True)),'only HC',o.count((False,True)),'only F1u',o.count((True,False)),'neither',o.count((False,False)))
