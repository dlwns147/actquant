"""agree425.py (step 425, files only; consult c186, Codex's pick; rule written 01-02 04:0x before it was run): does the agreement of two independent answers of a plan, no right / wrong label, order plans as the right answers do? .50, maths + puzzles.
R(plan) = share of items whose two draws BOTH end with a readable answer and give the same one. Beside: the same among items where all four draws of a pair end (content alone), and the share that ends.
FROZEN: RIGHT on all four pairs (Og over Of 8K, Og over Op, Oh, Oy at 8K + 16K) with the pooled paired interval above 0, AND a gap among items all of whose draws end, pooled interval above 0 = worth a search; the first without the second = it counts endings, no score of ours; any pair wrong = dropped. Items resampled inside length, 95 %.
agree425b.py: REPAIR, made after the first output was read (agree425.txt): the answer is taken after </think> only; the first form parsed puzzle grids out of the thinking text too. Rule unchanged."""
import sys,json,numpy as np
src=open('agree244.py').read();ns={};exec(src[:src.index('def grid')],ns) if 'def grid' in src else None
import re
i=src.index('def box');j=min([src.index(x,src.index('def grid')+5) for x in('\nfor ','\nif ','\nD=','\nA=','\nR=','\ng=','\nimport ') if x in src[src.index('def grid')+5:]]);ns={};exec('import json,re,numpy as np\n'+src[i:j],ns);box,grid=ns['box'],ns['grid']
from tokenizers import Tokenizer
T=Tokenizer.from_file(sys.argv[1]);B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';g=np.random.default_rng(425);M={};U={}
def arm(c,a):
    if (c,a) not in M:
        o={};S=json.load(open(f'{B}side_q179{c}50{a}.json'))['rows']
        for t,f in(('math',box),('zebra',grid)):
            for l in open(f'{B}rows_q179{c}50{a}_{t}.jsonl'):
                d=json.loads(l);s=S[d['id']];G=d['gen_ids'];k=len(G)-1-G[::-1].index(248069) if 248069 in G else None;x=f(T.decode(G[k+1:])) if s['stopped'] and k is not None else None;U[c,a,t]=U.get((c,a,t),np.zeros(4))+np.array([1,s['stopped'],s['stopped'] and x is None,s['stopped'] and s['right']],float);o[d['id']]=(x,bool(s['stopped']),float(s['right']))
        M[c,a]=o
    return M[c,a]
def key(x): return json.dumps(x,sort_keys=True) if not isinstance(x,str) else x
pool=[];pc=[]
for A,Bn,C in(('Og','Of','u'),('Og','Op','uv'),('Og','Oh','uv'),('Og','Oy','uv')):
    L=[];E=[]
    for c in C:
        X,Y=arm(c,A),arm(c,Bn);I=sorted({k[:-2] for k in X}&{k[:-2] for k in Y})
        f=lambda Z,i:float(Z[i+'#1'][0] is not None and Z[i+'#2'][0] is not None and key(Z[i+'#1'][0])==key(Z[i+'#2'][0]))
        L.append(np.array([[f(X,i)-f(Y,i),np.mean([X[i+s][2]-Y[i+s][2] for s in('#1','#2')]),np.mean([X[i+s][1]-Y[i+s][1] for s in('#1','#2')]),f(Y,i)] for i in I])*100)
        E.append(np.array([[f(X,i)-f(Y,i),f(Y,i)] for i in I if all(Z[i+s][1] for Z in(X,Y) for s in('#1','#2'))])*100)
    z=[];n=[0,0,0,0]
    for c in C:
        X,Y=arm(c,A),arm(c,Bn);I=sorted({k[:-2] for k in X}&{k[:-2] for k in Y});two=lambda Z,i:Z[i+'#1'][1] and Z[i+'#2'][1]
        z.append(np.mean([two(X,i)-0.-two(Y,i) for i in I])*100)
        for i in I:
            if two(X,i) and two(Y,i): n[0]+=f(X,i)>f(Y,i);n[1]+=f(X,i)<f(Y,i);n[2]+=any(Z[i+q][0] is None for Z in(X,Y) for q in('#1','#2'));n[3]+=1
    print('BOTH DRAWS END gap %+.1f | among %d items all four end: only first agrees %d, only second %d, items with an unreadable answer %d'%(np.mean(z),n[3],n[0],n[1],n[2]))
    bs=lambda L:np.array([np.mean([l[g.integers(len(l),size=len(l))].mean(0) for l in L],0) for _ in range(10000)])
    e=np.mean([l.mean(0) for l in L],0);b=bs(L);h=np.mean([l.mean(0) for l in E],0);q=bs(E);pool.append((e[0],b[:,0]));pc.append((h[0],q[:,0]));P=lambda v:'[%.1f, %.1f]'%tuple(np.percentile(v,(2.5,97.5)))
    print(f'{A} - {Bn} {C}: agreement {e[0]:+.1f} {P(b[:,0])} of {e[3]:.1f} | right {e[1]:+.1f} | ended {e[2]:+.1f} || all four end, {[len(x) for x in E]} items: agreement {h[0]:+.1f} {P(q[:,0])} of {h[1]:.1f}')
for n,v in(('agreement',pool),('among items that end in all draws',pc)): b=np.mean([x for _,x in v],0);print('POOLED',n,'%+.1f [%.1f, %.1f]'%(np.mean([x for x,_ in v]),*np.percentile(b,(2.5,97.5))))

for k,v in sorted(U.items()): print(k,'draws %d ended %d unreadable %d right among ended %d'%tuple(v))
