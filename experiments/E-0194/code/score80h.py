"""score80h.py: step 80, told beside: control HCF against HC, A2F, A2P (two seeds averaged per item; argument 1 = seed 1 only) (the split by the original: score82.py). Host, after score80.py grade"""
import os,sys
s=open(os.path.dirname(os.path.abspath(__file__))+'/score80.py').read();S0=s;ONE=sys.argv[1:]==['1'];sys.argv=['x','read'];exec(s[s.index('import sys'):s.index("G={a:arm(")].replace('__file__',repr(os.path.abspath(__file__))))
G={a:arm((a,) if ONE else (a,a+'2')) for a in('HC','HCF','A2F','A2P')};I0=sorted(G['HC'][0]);v=lambda a,I,T:100*np.mean([[g[k][0] and g[k][1]<=T and not g[k][2] for k in I] for g in G[a]],0)
rg=np.random.default_rng(0);exec(S0[S0.index('def c(d)'):S0.index('for n,I in(')])
for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('ZebraLogic',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    for T in(4096,8192,16384): x={a:v(a,I,T) for a in G};print(n,len(I),'by',T,'seed 1' if ONE else 'two seeds',' '.join('%s %.1f'%(a,x[a].mean()) for a in G),'| HCF - HC',q(c(x['HCF']-x['HC'])),'HCF - A2F',q(c(x['HCF']-x['A2F'])))
