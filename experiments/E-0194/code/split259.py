"""split259.py (host): p125's recount of step 257 by task: right by the all-2-bit reach of .50; arms at .50 as they are"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
def side(n):
    p=D+f'side_q179{n}.json';return json.load(open(p))['rows'] if os.path.exists(p) else None
R=np.random.default_rng(259)
for c,nm in zip('abc',('N4','N8','N16')):
    X,G=side(c+'50X'),side(c+'50G');L={}
    for A in(X,G):
        for i,x in A.items():
            if x['full']: L[i[:-2]]=max(L.get(i[:-2],0),x['n'])
    J=sorted({i[:-2] for i in X});T={'maths':[j for j in J if 'zebra' not in str(X[j+'#1'].get('task',j)).lower() and not j.startswith('y')]};T['puzzles']=[j for j in J if j not in T['maths']]
    f=lambda A,j:(sum(bool(A[j+s]['right']) and A[j+s]['n']<=L.get(j,10**9) for s in('#1','#2')))/2*100
    print(nm,{k:len(v) for k,v in T.items()})
    for n in('50X','70X','80X','70N','80N','50M','50XF3','50XF4','50XW','50XC'):
        A=side(c+n)
        if not A or set(A)!=set(X): continue
        s=''
        for k,v in T.items(): d=np.array([f(A,j)-f(X,j) for j in v]);b=d[R.integers(0,len(d),(10000,len(d)))].mean(1);s+=f' | {k} {np.mean([f(A,j) for j in v]):.1f}, minus X {d.mean():+.1f} [{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}]'
        print('  ',n,s)
