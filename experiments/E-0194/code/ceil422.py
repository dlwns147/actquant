# ceil422.py (step 422, files only, post hoc): THE MOST A METHOD CAN WIN BY BEING CLOSER TO THE UNCOMPRESSED MODEL, at .50: W4 alone - the method, right answers among texts that end inside the METHOD's own memory wall, maths, puzzles, KOR logic with equal weight (pool409's weights). W4 alone = state, KV not coded (step 408)
import sys,json,numpy as np
o=sys.stdout;sys.stdout=open('/dev/null','w');exec(open('split409.py').read());sys.stdout=o
g=np.random.default_rng(422);RS=B+'results/side';R=lambda f:json.load(open(RS+f+'.json'))['rows'];n=20000;X={k:[] for k in('math','zebra')};Y={k:[] for k in X};Z={k:[] for k in X}
for c in 'ruv':
    wl={int(k):v+128 for k,v in json.load(open(f'wall407_{c}50.json')).items()};W4=R(f'408_{c}');G=[R(f'_q179{c}50Og'),R(f'_q179{c}50Ov')];O=R(f'_q179{c}50Oz');I_=sorted({i[:-2] for i in W4})
    for t in X:
        Jt=[i for i in I_ if G[0][i+'#1']['task']==t];m=lambda w:100*np.array([np.mean([bool(x[j+s]['right']) and x[j+s]['n']<=wl[G[0][j+s]['p']] for x in w for s in('#1','#2')]) for j in Jt]);ix=g.integers(len(Jt),size=(n,len(Jt)))
        for D,w in((X,[W4]),(Y,[O])): d=m(w)-m(G);D[t].append((d.mean(),d[ix].mean(1)))
        d=X[t][-1];print(c,t,'W4 alone - method, right inside the wall %+.1f [%.1f, %.1f]'%(d[0],*np.percentile(d[1],(2.5,97.5))))
ix=g.integers(len(I),size=(n,len(I)))
for nm,D,k in(('W4 alone',X,'W4'),('nothing lowered',Y,'Oz')):
    p=[np.mean([a for a,_ in D[t]]) for t in D];b=[np.mean([q for _,q in D[t]],0) for t in D];d=(E[k]-E['Og'])[:,1];p.append(d.mean());b.append(d[ix].mean(1));print(nm,'- method: maths %+.1f puzzles %+.1f KOR %+.1f'%tuple(p),'| mean %+.2f [%.2f, %.2f] (95 %%)'%(np.mean(p),*np.percentile(np.mean(b,0),(2.5,97.5))))
