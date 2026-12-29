"""grade273.py (host): step 273, rules in mk273.py (frozen before any output). `test`: X against itself gives 0"""
import sys,os,json,numpy as np;H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import grade269 as G,mk268 as M,tokenizers
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[M.gen(i) for i in range(M.NI)];n=M.N;W=np.random.default_rng(0).multinomial(M.NI,[1/M.NI]*M.NI,20000);Y={};E={}
FL=dict(Z='q179t68Xz',XH='q179t69XH',XK='q179t69XK',**{'X'+a:'q179t73X'+a for a in('a','d','e','sH','sK')})
for k,f in FL.items():
    f=G.D+f'E-0194/b/{f}.jsonl'
    if not os.path.exists(f): continue
    o={}
    for l in open(f): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=(G.one(*I[i],T.decode(r['gen'])),bool(r.get('stopped')),len(r['gen']))
    if len(o)==M.NI: Y[k]=np.stack([o[i][0] for i in range(M.NI)]);E[k]=(100*np.mean([o[i][1] for i in o]),np.mean([o[i][2] for i in o]))
lag=np.full((M.NI,n),-1);cl={a:np.zeros((M.NI,n),bool) for a in Y}
for i,(s,P) in enumerate(I):
    last={};ok={a:{} for a in Y}
    for k,(c,_,_) in enumerate(P):
        if c in last: lag[i,k]=k-last[c]
        last[c]=k
        for a in Y: r=Y[a][i,k];cl[a][i,k]=ok[a].get(c,True) and r[3]==0 and r[1]==0;ok[a][c]=ok[a].get(c,True) and r[4]==1
R=lambda a,l=0,h=n:100*(Y[a][:,l:h,4]>0).mean(1)
def pair(a,b,l,h,q,far=0):
    m=cl[a]&cl[b]&(lag>far);t=np.zeros_like(m);t[:,l:h]=1;m&=t;e=[(m&(Y[z][:,:,0]>0)).sum(1) for z in(a,b)];k=m.sum(1);f=lambda w:100*(w@(e[0]-e[1]))/np.maximum(w@k,1);v=f(W);return f'{e[0].sum()} : {e[1].sum()} of {k.sum()}  {f(np.ones(M.NI)):+.2f} [{np.percentile(v,q):.2f}, {np.percentile(v,100-q):.2f}]'
def ci(d,q=2.5): v=W@d/M.NI;return f'{d.mean():+.1f} [{np.percentile(v,q):.1f}, {np.percentile(v,100-q):.1f}]'
if 'test' in sys.argv: print(pair('XH','XH',260,375,1),pair('XH','Z',260,375,2.5));sys.exit()
for a in Y: print(f'{a:4} right {R(a).mean():.1f} | lines 1-115 {R(a,0,115).mean():.1f}, 116-260 {R(a,115,260).mean():.1f}, 261-375 {R(a,260,375).mean():.1f} | ends by itself {E[a][0]:.0f} % | tokens {E[a][1]:.0f} | a line missing {100*(Y[a][:,:,3]>0).mean():.1f} %')
for a,b,l,h,q in(('Xa','XH',260,375,.85),('Xd','XH',260,375,.85),('Xe','XH',260,375,.85),('XsH','XH',260,375,1.25),('XsK','XK',214,405,1.25)):
    if a in Y: print(f'{a} - {b}: new errors {pair(a,b,l,h,q)} ({100-2*q:.1f} %) | whole text {pair(a,b,0,n,2.5)} | over 32 lines back {pair(a,b,l,h,2.5,32)} | right {ci(R(a)-R(b))} ; lines {l+1}-{h} {ci(R(a,l,h)-R(b,l,h))}')
