"""score79.py: step 79, frozen reading: HN = HC with F1's lasting noise in layers 8-15, FQ = F1u with HX1017's; closed by 4,096, 546 puzzles, paired. Host"""
s=open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/score78.py').read();exec(s[s.index('import json'):s.index('V=dict')])
V=dict(HC=rd('E-0194/b/HC_0[0-7].jsonl'),F1u=rd('E-0194/b/F1u_0[0-7].jsonl'),HN=rd('E-0191/out/f/t79_HN_[0-3].jsonl'),FQ=rd('E-0191/out/f/t79_FQ_[0-3].jsonl'));I=sorted(V['HC']);h=np.array([V['HC'][k][1] for k in I]);X={a:np.array([V[a][k][0] for k in I]) for a in V}
exec(s[s.index('def c(d)'):s.index("print('end token")])
for n,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)): print(n,int(m.sum()),' '.join('%s %.1f'%(a,X[a][m].mean()) for a in X),'| HN - HC',q(c((X['HN']-X['HC'])[m])),'| FQ - F1u',q(c((X['FQ']-X['F1u'])[m])))
a,b=c(X['HN']-X['HC']),c(X['FQ']-X['F1u']);A1,B1=a[0]<=-4 and a[2]<0,b[0]>=4 and b[1]>0
print('FROZEN:','AMOUNT IS THE CAUSE OF THE GAP' if A1 and B1 else 'ONE SIDE: '+('noise harms HC' if A1 else 'less noise helps F1') if A1 or B1 else 'NOT' if a[0]>-2 and b[0]<2 else 'OPEN')
