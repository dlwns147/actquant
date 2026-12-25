"""score79.py: step 79 as corrected: F1u, layers 8-15, noise scaled down: FD = 44 slow heads to HX1017's, FC = control, 125 fast two-bit heads; closed by 4,096, 546 puzzles, paired. Host"""
s=open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/score78.py').read();exec(s[s.index('import json'):s.index('V=dict')])
V=dict(HC=rd('E-0194/b/HC_0[0-7].jsonl'),F1u=rd('E-0194/b/F1u_0[0-7].jsonl'),K1=rd('E-0191/out/f/t68_K1_[0-3].jsonl'),FD=rd('E-0191/out/f/t79_FD_[0-3].jsonl'),FC=rd('E-0191/out/f/t79_FC_[0-3].jsonl'));I=sorted(V['HC']);h=np.array([V['HC'][k][1] for k in I]);X={a:np.array([V[a][k][0] for k in I]) for a in V}
exec(s[s.index('def c(d)'):s.index("print('end token")])
for n,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)): print(n,int(m.sum()),' '.join('%s %.1f'%(a,X[a][m].mean()) for a in X),'| over F1u:',' '.join(f'{k} {q(c((X[k]-X["F1u"])[m]))}' for k in('FD','FC','K1')),'| FD - FC',q(c((X['FD']-X['FC'])[m])))
a,b,d=c(X['FD']-X['F1u']),c(X['FC']-X['F1u']),c(X['FD']-X['FC']);print('FROZEN:','LASTING NOISE IS THE HARM' if a[0]>=4 and a[1]>0 and d[1]>0 else 'ANY NOISE' if a[0]>=4 and b[0]>=4 and d[1]<=0<=d[2] else 'NOT' if a[0]<2 else 'OPEN')
