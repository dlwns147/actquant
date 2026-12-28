"""haz216.py: closing chance on the original's own texts (step 216), POST HOC: expected closes before the true place, and at it, by arm, task and window; ratio to R, items resampled"""
import runpy,io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): G=runpy.run_path('read216.py')
S,K,E,TK=G['S'],G['K'],G['E'],G['TK'];g=np.random.default_rng(1)
H=lambda a,i,j,J:np.array([np.exp(S[a][k][i:min(j,E[k]),1]).sum() for k in J])
def ra(u,v): I=g.integers(0,len(u),(20000,len(u)));b=u[I].sum(1)/v[I].sum(1);return f'{u.sum()/v.sum():.2f} [{np.quantile(b,.025):.2f}, {np.quantile(b,.975):.2f}]'
for t in('all','math','zebra'):
    J=[k for k in K if t in('all',TK[k])]
    for n,i,j in(('0-10.5K',0,10500),('10.5K on',10500,1<<30),('whole',0,1<<30)):
        r=H('R',i,j,J);print(t,n,f'R {r.mean():.3f} median {np.median(r):.3f}','|',' | '.join(f'{a} / {b} '+ra(H(a,i,j,J),H(b,i,j,J)) for a,b in(('Q0','R'),('V','X'),('X','R'),('O','X'),('T','X'))))
    print('   p at the true close: mean',{a:round(float(np.mean([np.exp(S[a][k][E[k],1]) for k in J])),3) for a in S})
