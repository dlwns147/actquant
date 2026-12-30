"""room300.py (host): room in answers for step 300's counters: uncut rows (A = uncompressed but W4, Z = 8-bit state, KV 4) against X and F over the lines BOTH write"""
import json,numpy as np,grade269 as G,mk268 as M,tokenizers
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[M.gen(i) for i in range(M.NI)];W=np.random.default_rng(0).multinomial(M.NI,[1/M.NI]*M.NI,4000)
def read(f):
    o={}
    for l in open(G.D+f'E-0194/b/{f}.jsonl'): r=json.loads(l);o[int(r['group'].split('_')[1])]=G.one(*I[int(r['group'].split('_')[1])],r.get('text') or T.decode(r['gen']))
    return np.stack([o[i] for i in range(M.NI)])
ci=lambda d:f'{d.mean():+.1f} [{np.percentile(W@d/M.NI,2.5):.1f}, {np.percentile(W@d/M.NI,97.5):.1f}]'
Y={k:read(f) for k,f in dict(A='ref268_A',Z='q179t68Xz',XH='q179t69XH',FH='q179t69FH',XK='q179t69XK',FK='q179t69FK').items()};end={k:np.array([np.flatnonzero(y[i,:,3]==0).max(initial=-1)+1 for i in range(M.NI)]) for k,y in Y.items()}
for a,b in(('A','XH'),('Z','XH'),('A','FH'),('Z','FH'),('FH','XH'),('A','XK'),('Z','XK'),('Z','FK'),('A','Z')):
    e=np.minimum(end[a],end[b]);f=lambda k,h:np.array([100*h(Y[k][i,:e[i]]).mean() for i in range(M.NI)]);r=lambda y:y[:,4]>0;q=lambda y:(y[:,:4]>0).any(1)
    c1=lambda h,z:np.array([100*h(Y[z][i,int(2*e[i]/3):e[i]]).mean() for i in range(M.NI)])
    print(a,'-',b,'right',ci(f(a,r)-f(b,r)),'| fresh errors',ci(f(a,q)-f(b,q)),'(%.2f, %.2f)'%(f(a,q).mean(),f(b,q).mean()),'median text (%.2f, %.2f)'%(np.median(f(a,q)),np.median(f(b,q))),'| last third right',ci(c1(r,a)-c1(r,b)))
