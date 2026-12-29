"""pool258.py (host): step 258, no GPU, two checks named by c178.
(1) STRETCH (all four): does damage make texts longer, so that the ceiling of room257.py is no ceiling? X .50 against X .80 and N .80, same item, seed index: texts both ended: length ratio; and how many texts one arm rescues and loses by the reach of .50 (turnover); the same turnover between the two seeds of ONE arm is the noise
(2) POOL (Codex D, hindsight = optimistic): existing X .80 texts, random groups of 8 of one class start together under 8 x their .50 memory; a text needs at least the all-2-bit bytes; a text that ends gives all back; when the pool is over, the text with most tokens to go is dropped. Share that ends, against each text alone under its own .50. Codex: dead under +5 points"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';side=lambda c,r,a:json.load(open(D+f'side_q179{c}{r}{a}.json'))['rows']
FL=lambda p,n:5750880+4194304+589824*((p+n)//128);rng=np.random.default_rng(258)
for c,nm in zip('abc',('N4','N8','N16')):
    X5,X8,N8,G=side(c,50,'X'),side(c,80,'X'),side(c,80,'N'),side(c,50,'G');L={}
    for A in(X5,G):
        for i,x in A.items():
            if x['full']: L[i[:-2]]=max(L.get(i[:-2],0),x['n'])
    r=lambda A,i:bool(A[i]["right"]) and A[i]['n']<=L.get(i[:-2],10**9);J=sorted(X5)
    ended=lambda A,i:A[i]['right'] or (not A[i]['full'] and A[i]['n']<max(v['n'] for v in A.values())*.999)
    for n2,B in(('X .80',X8),('N .80',N8)):
        k=[i for i in J if r(X5,i) and r(B,i)];q=np.log([X5[i]['n']/B[i]['n'] for i in k]);b=q[rng.integers(0,len(q),(10000,len(q)))].mean(1);a=np.array([[r(X5,i),r(B,i)] for i in J])
        print(f'{nm} {n2}: both right by the reach {len(k)}, X .50 length / its length {np.exp(q.mean()):.3f} [{np.exp(np.percentile(b,2.5)):.3f}, {np.exp(np.percentile(b,97.5)):.3f}] | only X .50 {(a[:,0]&~a[:,1]).sum()}, only {n2} {(a[:,1]&~a[:,0]).sum()} of 400')
    I=[j for j in J if j.endswith('#1')];a=np.array([[r(X5,i),r(X5,i[:-1]+'2')] for i in I]);print(f'   noise: two seeds of X .50 differ in {(a[:,0]!=a[:,1]).sum()} of 200 = {2*(a[:,0]!=a[:,1]).sum()} of 400')
    F=[FL(X5[i]['p'],X5[i]['n']+1)-X5[i]['M'] for i in J if X5[i]['full']];print('   check: bytes needed by the next token over the memory at a full end: min',min(F),'max',max(F))
    al=[X8[i]['right'] for i in J];alone=[X8[i]['right'] and FL(X8[i]['p'],X8[i]['n'])<=X5[i]['M'] for i in J]
    for K in(8,32):
        o=[]
        for _ in range(60 if K==8 else 20):
            P=rng.permutation(400);w=0
            for g in range(0,400-K+1,K):
                T=[X8[J[i]] for i in P[g:g+K]];B=sum(X5[J[i]]['M'] for i in P[g:g+K]);act=list(range(K));t=0
                while act:
                    t+=128;e=[k for k in act if T[k]['n']<=t]
                    while sum(FL(T[k]['p'],min(t,T[k]['n'])) for k in act)>B: k=max(act,key=lambda k:T[k]['n']);act.remove(k);e=[v for v in e if v!=k]
                    for k in e: w+=T[k]['right'];act.remove(k)
            o.append(100*w/(400//K*K))
        print(f'   pool of {K}: right {np.mean(o):.1f} (between draws {np.std(o):.1f}) | each alone {100*np.mean(alone):.1f} | no limit {100*np.mean(al):.1f}')
