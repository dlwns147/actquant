"""score84.py: step 84, frozen reading of plan.md (host, after score80.py grade A2R A2R2): A2F - A2R, right by 8,192 and at the cap, two seeds per item; also closed / cut, against A2u"""
import os,sys
f=os.path.dirname(os.path.abspath(__file__))+'/score80.py';S0=open(f).read();sys.argv=['x','read'];exec(S0[S0.index('import sys'):S0.index("G={a:arm(")].replace('__file__',repr(f)));exec(S0[S0.index('def c(d)'):S0.index('for n,I in(')])
G={a:arm((a,a+'2')) for a in('A2F','A2R','A2u','A2P','HC')};I0=sorted(G['HC'][0]);v=lambda a,I,T:100*np.mean([[g[k][0] and g[k][1]<=T and not g[k][2] for k in I] for g in G[a]],0)
for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('ZebraLogic',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    print('##',n,len(I),'mean tokens',{a:round(float(np.mean([[g[k][1] for k in I] for g in G[a]]))) for a in G},'cut at the cap',{a:round(100*float(np.mean([[bool(g[k][2]) for k in I] for g in G[a]])),1) for a in G})
    for T in(4096,8192,16384):
        x={a:v(a,I,T) for a in G};K[n,T]=c(x['A2F']-x['A2R']);print('  by',T,' '.join('%s %.1f'%(a,x[a].mean()) for a in G),'| A2F - A2R',q(K[n,T]),'| A2R - A2u',q(c(x['A2R']-x['A2u'])),'| by seed A2F - A2R',['%+.1f'%(100*np.mean([float(a[k][0] and a[k][1]<=T and not a[k][2])-float(b[k][0] and b[k][1]<=T and not b[k][2]) for k in I])) for a,b in zip(G['A2F'],G['A2R'])])
a,b=K['all',8192],K['all',16384];print('FROZEN','THE HEADS MATTER' if a[1]>0 else 'DOSE SUFFICES' if a[2]<2 and b[2]<2 else 'OPEN')
