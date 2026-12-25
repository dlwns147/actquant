"""post80.py: step 80, post hoc: A2F and HC against A2u (same widths, no added forgetting) and against plain HX1017; right by 4,096 / 8,192 / 16,384, two seeds per item. Host"""
import os,sys
s=open(os.path.dirname(os.path.abspath(__file__))+'/score80.py').read();S0=s;sys.argv=['x','read'];exec(s[s.index('import sys'):s.index("G={a:arm(")].replace('__file__',repr(os.path.abspath(__file__))));exec(S0[S0.index('def c(d)'):S0.index('for n,I in(')])
G={a:arm((a,a+'2')) for a in('HC','A2F','A2P','A2u','HX1017')} if os.path.exists(A+'E-0194/b/results/pu_HX10172_math.jsonl') else {a:arm((a,a+'2')) for a in('HC','A2F','A2P','A2u')}
I0=sorted(G['HC'][0]);v=lambda a,I,T:100*np.mean([[g[k][0] and g[k][1]<=T and not g[k][2] for k in I] for g in G[a]],0);print(list(G))
for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('ZebraLogic',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    for T in(4096,8192,16384): x={a:v(a,I,T) for a in G};print(n,T,'A2F-A2u',q(c(x['A2F']-x['A2u'])),'HC-A2u',q(c(x['HC']-x['A2u'])),'A2P-A2u',q(c(x['A2P']-x['A2u'])))
# same item both seeds: how often do two seeds of one arm disagree
for a in G: print(a,'items whose two seeds differ at the cap',sum((g0:=G[a][0])[k][0]!=G[a][1][k][0] for k in I0))
