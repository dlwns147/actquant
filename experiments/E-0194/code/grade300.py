"""grade300.py (host): step 300 counters, frozen 12-30 15:10 (log.md): right % of 420 required lines, fill (F: X's prices, only the write rule differs; P: new prices) - X (step 269b), paired over the 100 counter texts,
caps .50 (H), .60 (K). Gain at a cap: difference >= +2.0 points with the 95 % interval above 0. Beside: ends, tokens, quarters of the lines, and against F where P is there. Read only when both files hold all 100 texts."""
import sys,os,json,numpy as np;import grade269 as G,mk268 as M,tokenizers
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[M.gen(i) for i in range(M.NI)];n=M.N;W=np.random.default_rng(0).multinomial(M.NI,[1/M.NI]*M.NI,4000)
def read(f):
    o={}
    for l in open(G.D+f'E-0194/b/{f}.jsonl'): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=(G.one(*I[i],T.decode(r['gen'])),bool(r.get('stopped')),len(r['gen']))
    assert len(o)==M.NI,(f,len(o));return np.stack([o[i][0] for i in range(M.NI)]),100*np.mean([o[i][1] for i in o]),np.mean([o[i][2] for i in o])
ci=lambda d:f'{d.mean():+.1f} [{np.percentile(W@d/M.NI,2.5):.1f}, {np.percentile(W@d/M.NI,97.5):.1f}]'
q=lambda Y,a,b:100*(Y[0][:,a:b,4]>0).mean(1);Q=range(0,n,n//4)
for c,t in(('H','.50'),('K','.60')):
    A={a:read(f'q179t69{a}{c}') for a in 'XFP' if os.path.exists(G.D+f'E-0194/b/q179t69{a}{c}.jsonl')}
    for a,Y in A.items(): print(t,a,'right %.1f'%q(Y,0,n).mean(),'by quarter',[round(q(Y,s,s+n//4).mean(),1) for s in Q],'ends %.0f %% tokens %.0f'%Y[1:])
    for a,b in(('F','X'),('P','X'),('P','F')):
        if a in A and b in A: print(t,a,'-',b,ci(q(A[a],0,n)-q(A[b],0,n)),'by quarter',[ci(q(A[a],s,s+n//4)-q(A[b],s,s+n//4)) for s in Q])
