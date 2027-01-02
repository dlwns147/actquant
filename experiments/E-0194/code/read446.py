"""read446.py [FOLDER with the npz files] (host, numpy; step 446): what do the 98 heads that gain nothing from W9 read differently from their 98 controls (same layers and half lives)
GROUPS  98 = meta.wf of q179kr6Ch, controls q179kr6Cc, slowest 77 q179kr6Gr, all 768. Mean over heads of a quantity; texts resampled 10,000 times, 95 %. CONTRAST 98 - controls: group means inside each layer, then the plain mean over the layers that hold both
SETS    maths + puzzles (rq446_0, _1: 24 texts) and counters (rq446c_0, _1: 16), apart
QUANTITIES, a head: sums over texts and tokens first, then the ratio; all but |y|^2 are bounded, so no single head with a tiny read carries a mean
  e LAG       |single writes of that lag|^2 / (all single writes + |far|^2); far is the energy of one sum, the others are sums of energies
  rec<=L      |sum of lags <= L|^2 / (that + |rest|^2);  cos<=L  mean cosine of the two;  rcn<=L  the same share from mean norms
  whole<=L    |read|^2 / (|sum of lags <= L|^2 + |rest|^2): 1 = the two do not see each other, under 1 = they cancel
  erase       |b k'S|^2 / (that + |b v|^2);  cos(k'S,v)
  top5        share of |y|^2 in the 5 % largest sampled tokens (mean over texts);  lg|y|^2  log10 of the mean
  (o) = through norm, gate and out_proj of the layer
LIST    at the end: contrasts whose interval excludes 0 on both sets, with the signs; no correction for the number of quantities, which is printed"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=sys.argv[1]+'/' if len(sys.argv)>1 else D+'E-0194/b/'
wf=lambda n:np.array(json.load(open(D+f'E-0191/specs/q179kr6{n}.json'))['rows'][0]['meta']['wf']);H,C,G=wf('Ch'),wf('Cc'),wf('Gr');assert (np.bincount(H//32,minlength=24)==np.bincount(C//32,minlength=24)).all() and not set(H)&set(C)
LAG=[str(i) for i in range(17)]+[f'{2**i+1}-{2**(i+1)}' for i in range(4,12)]+['far'];mean=lambda ix:np.bincount(ix,minlength=768)/len(ix);L=np.unique(H//32)
con=sum(np.bincount(H[H//32==l],minlength=768)/(H//32==l).sum()-np.bincount(C[C//32==l],minlength=768)/(C//32==l).sum() for l in L)/len(L);P=np.stack([mean(H),mean(C),mean(G),np.full(768,1/768),con])          # group weights over heads
def quant(s):
    """s: sums over texts [768, ...] -> names, values [768, quantities]"""
    N,Q=[],[];add=lambda n,q:(N.extend(n),Q.append(q.reshape(768,-1)));c=s['cuts'];d=lambda a,b:a/np.maximum(b,1e-300)
    for o,t in(('',''),('_o',' (o)')):
        e,r,z=s['e'+o],s['rec'+o],s['rest'+o];add([f'e {l}{t}' for l in LAG],d(e,e.sum(1,keepdims=True)));add([f'rec<={l}{t}' for l in c],d(r,r+z));add([f'cos<={l}{t}' for l in c],s['cos'+o]/s['ns'])
        add([f'rcn<={l}{t}' for l in c],d(s['recn'+o],s['recn'+o]+s['restn'+o]));add([f'whole<={l}{t}' for l in c],d(s['y2'+o][:,None],r+z))
    add(['erase'],d(s['er2'],s['er2']+s['wr2']));add(["cos(k'S,v)"],s['ecos']/s['ns']);add(['top5'],s['t5']);add(['lg|y|^2'],np.log10(np.maximum(s['y2']/s['ns'],1e-300)));return N,np.concatenate(Q,1)
KEYS=[k+o for o in('','_o') for k in('e','rec','rest','cos','recn','restn','y2')]+['er2','wr2','ecos'];RES={};g=np.random.default_rng(446)
for nm,fs in(('maths + puzzles',('rq446_0','rq446_1')),('counters',('rq446c_0','rq446c_1'))):
    Z=[np.load(B+f+'.jsonl.sg446.npz') for f in fs];ns=int(Z[0]['ns']);assert all(int(z['ns'])==ns for z in Z);X={k:np.concatenate([z[k] for z in Z]) for k in KEYS};X['t5']=np.concatenate([z['top5']/np.maximum(z['y2'],1e-300) for z in Z]);n=len(X['y2']);cuts=Z[0]['cuts'].tolist()
    def val(w):          # w: how often each text is drawn
        s={k:np.tensordot(w,x,1) for k,x in X.items()};s['t5']=s['t5']/w.sum();s.update(ns=ns*w.sum(),cuts=cuts);N,q=quant(s);return N,P@q
    N,p=val(np.ones(n));bs=np.stack([val(w)[1] for w in g.multinomial(n,[1/n]*n,10000).astype(float)]);lo,hi=np.quantile(bs,[.025,.975],axis=0);RES[nm]=(p[4],lo[4],hi[4]);print(f'\n== {nm}: {n} texts, {ns} reads a text; mean over heads [95 %]');print(f'{"":18s}'+''.join(f'{x:26s}' for x in('98','controls','slowest 77','all','98 - controls')))
    for i,a in enumerate(N): print(f'{a:18s}'+''.join(f'{f"{p[j,i]:.4f} [{lo[j,i]:.4f}, {hi[j,i]:.4f}]":26s}' for j in range(5)))
U,W=RES.values();ex=lambda r:(r[1]>0)|(r[2]<0);both=ex(U)&ex(W);print(f'\n== contrast 98 - controls excludes 0 on BOTH sets: {both.sum()} of {len(N)} quantities (many of them overlap); maths + puzzles {ex(U).sum()}, counters {ex(W).sum()}')
for i in np.flatnonzero(both): print(f'{N[i]:18s} maths + puzzles {U[0][i]:+.4f} [{U[1][i]:+.4f}, {U[2][i]:+.4f}] | counters {W[0][i]:+.4f} [{W[1][i]:+.4f}, {W[2][i]:+.4f}] | sign '+('same' if U[0][i]*W[0][i]>0 else 'OPPOSITE'))
