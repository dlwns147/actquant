"""look290.py (host): what arm L writes after X's end on the counters: samples, and lines after X's end by outcome (right / wrong value / absent) for L and P, against Z (nothing cut) on the same lines"""
t=open('grade290.py').read();exec(t[:t.index("for a in Y: print")])
g=lambda f:{int(json.loads(l)['group'].split('_')[1]):json.loads(l)['gen'] for l in open(G.D+f'E-0194/b/{f}.jsonl')}
x,l,p=g('q179t69XH'),g('q179t50WLH'),g('q179t50WPH')
for i in(0,1,2,3): print(f'--- text {i} | last of X:',repr(T.decode(x[i][-60:])),'\n  L goes on:',repr(T.decode(l[i][len(x[i]):len(x[i])+260])),'\n  P there  :',repr(T.decode(p[i][len(x[i]):len(x[i])+120])))
import collections
n=[len(l[i])-len(x[i]) for i in range(M.NI)];print('tokens after X end: median',np.median(n),'min',min(n))
nl=[sum(c==T.encode('\n',add_special_tokens=False).ids[0] or '\n' in T.decode([c]) for c in l[i][len(x[i]):]) for i in range(M.NI)];print('line breaks written after X end: median',np.median(nl))
print('mean of the grader columns (recall error, .., .., .., right) over lines 361 to 420:');[print(' ',a,np.round(Y[a][:,360:420].mean((0,1)),3)) for a in('Z','X','L','P')]
