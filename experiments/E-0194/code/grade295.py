"""grade295.py (host): step 295, frozen in mk295.py: right % of 420 required lines, X (step 269b) - F (X's own end plan from the first token), paired over the 100 counter texts, caps .50 (H), .60 (K); by quarters of the lines, ends, tokens, new recall errors on matched accesses"""
import sys,os,json,numpy as np;import grade269 as G,mk268 as M,tokenizers
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[M.gen(i) for i in range(M.NI)];n=M.N;W=np.random.default_rng(0).multinomial(M.NI,[1/M.NI]*M.NI,4000)
def read(f):
    o={}
    for l in open(G.D+f'E-0194/b/{f}.jsonl'): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=(G.one(*I[i],T.decode(r['gen'])),bool(r.get('stopped')),len(r['gen']))
    assert len(o)==M.NI,(f,len(o));return np.stack([o[i][0] for i in range(M.NI)]),100*np.mean([o[i][1] for i in o]),np.mean([o[i][2] for i in o])
ci=lambda d:f'{d.mean():+.1f} [{np.percentile(W@d/M.NI,2.5):.1f}, {np.percentile(W@d/M.NI,97.5):.1f}]'
for c,t in(('H','.50'),('K','.60')):
    if not os.path.exists(G.D+f'E-0194/b/q179t95XF{c}.jsonl'): print(t,'missing');continue
    X,F=read(f'q179t69X{c}'),read(f'q179t95XF{c}');q=lambda Y,a,b:100*(Y[0][:,a:b,4]>0).mean(1)
    for m,Y in(('X',X),('F',F)): print(t,m,'right %.1f'%q(Y,0,n).mean(),'by quarter of the lines',[round(q(Y,a,a+n//4).mean(),1) for a in range(0,n,n//4)],'ends %.0f %% tokens %.0f'%Y[1:])
    print(t,'X - F right',ci(q(X,0,n)-q(F,0,n)),'by quarter',[ci(q(X,a,a+n//4)-q(F,a,a+n//4)) for a in range(0,n,n//4)])
for gk in('q179t95GK','q179t95GKf'):
  f=G.D+f'E-0194/b/{gk}.jsonl'
  if os.path.exists(f): X,g=read('q179t69XK'),read(gk);q=lambda Y,a,b:100*(Y[0][:,a:b,4]>0).mean(1);print('.60 GGA+PW fixed split',gk,'right %.1f'%q(g,0,n).mean(),'ends %.0f %% tokens %.0f'%g[1:],'X - G',ci(q(X,0,n)-q(g,0,n)),'by quarter',[ci(q(X,a,a+n//4)-q(g,a,a+n//4)) for a in range(0,n,n//4)])
