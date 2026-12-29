"""grade269b.py (host): steps 269b, 269c, the counters at the SETTLED caps (H .50, K .60): X against N (PM-KVQ, 8-bit state) and A, H, I (PM-KVQ on a fixed GGA+PW state of mean 4, 5, 6 bit). FROZEN before any output:
 1 right of the 420 required lines (cut lines count as not right)      2 right in lines after N has all KV at 2 bit and inside N's reach (.50: lines 116 to 260; .60: 215 to 405)      3 new recall errors on matched accesses in the lines of 2 (pair269.py's rule), a 100
 X BETTER than a rival at a cap if 1 AND 3 are shown (lower end > 0; upper end < 0), five rivals and two caps are told all"""
import sys,os,json,numpy as np;H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import grade269 as G,mk268 as M,tokenizers
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[M.gen(i) for i in range(M.NI)];n=M.N;W=np.random.default_rng(0).multinomial(M.NI,[1/M.NI]*M.NI,4000);WIN=dict(H=(115,260),K=(214,405));Y={};E={}
NM=dict(X='OUR METHOD',N='PM-KVQ, 8-bit state',A='PM-KVQ, GGA+PW 4 bit',H='PM-KVQ, GGA+PW 5 bit',I='PM-KVQ, GGA+PW 6 bit')
def read(k,f):
    f=G.D+f'E-0194/b/{f}.jsonl'
    if not os.path.exists(f): return
    o={}
    for l in open(f): r=json.loads(l);o[int(r['group'].split('_')[1])]=(G.one(*I[int(r['group'].split('_')[1])],T.decode(r['gen'])),bool(r.get('stopped')),len(r['gen']))
    if len(o)==M.NI: Y[k]=np.stack([o[i][0] for i in range(M.NI)]);E[k]=(np.mean([o[i][1] for i in range(M.NI)]),np.mean([o[i][2] for i in range(M.NI)]))
read('Z','q179t68Xz')
for c in 'HK':
    for a in NM: read(a+c,f'q179t69{a}{c}')
lag=np.full((M.NI,n),-1);cl={a:np.zeros((M.NI,n),bool) for a in Y}
for i,(s,P) in enumerate(I):
    last={};ok={a:{} for a in Y}
    for k,(c,_,_) in enumerate(P):
        if c in last: lag[i,k]=k-last[c]
        last[c]=k
        for a in Y: r=Y[a][i,k];cl[a][i,k]=ok[a].get(c,True) and r[3]==0 and r[1]==0;ok[a][c]=ok[a].get(c,True) and r[4]==1
ci=lambda d:f'{d.mean():+.1f} [{np.percentile(W@d/M.NI,2.5):.1f}, {np.percentile(W@d/M.NI,97.5):.1f}]';R=lambda a,l=0,h=n:100*(Y[a][:,l:h,4]>0).mean(1)
if 'Z' in Y: print('nothing cut (Z): right %.1f'%R('Z').mean())
for c in 'HK':
    l,h=WIN[c];print('cap','.50' if c=='H' else '.60','| right % of 420 | lines',l+1,'to',h,'| ends by itself % | tokens')
    for a in NM:
        if a+c in Y: print(f'  {NM[a]:22} | {R(a+c).mean():.1f} | {R(a+c,l,h).mean():.1f} | {100*E[a+c][0]:.0f} | {E[a+c][1]:.0f}')
    for b in 'NAHI':
        if 'X'+c in Y and b+c in Y:
            m=cl['X'+c]&cl[b+c]&(lag>0);t=np.zeros_like(m);t[:,l:h]=1;o=[]
            for q in(m&t,m&t&(lag>32)): e=[(q&(Y[z+c][:,:,0]>0)).sum(1) for z in('X',b)];k=q.sum(1);f=lambda w:100*(w@(e[0]-e[1]))/np.maximum(w@k,1);v=f(W);o.append(f'{e[0].sum()}:{e[1].sum()} of {k.sum()} {f(np.ones(M.NI)):+.2f} [{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]')
            print(f'  X - {NM[b]:20}: right {ci(R("X"+c)-R(b+c))} | in the window {ci(R("X"+c,l,h)-R(b+c,l,h))} | new errors {o[0]} | over 32 lines {o[1]}')
