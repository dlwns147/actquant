"""read234.py [KEYS] (host): step 234 (frozen rule in mk234.py). KEYS default 1234567 = the puzzles, 8 = maths, 0 = smoke. sums over the tokens after the cut, a text; error = text bootstrap"""
import json,sys,numpy as np
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';TE=248069;A='NAGWQPVDFC';T=None
T=Tokenizer.from_file('/data-store1/leesangjun/SSD/SJ/actquant_rloop/models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
def cand(x):
    """COL order of refill234.py -> candidate prices a token"""
    pp=np.maximum;return dict(DS=pp(0,x[:,0]),RK=x[:,1],FK=x[:,2],CX=x[:,5],OP=pp(0,np.log(x[:,6]/pp(x[:,7],1e-30))),SO=x[:,14],TV=x[:,8],DH=x[:,4]-x[:,3],SG=x[:,0])
X={};G={};cut={};hin={}
for k in(sys.argv[1] if len(sys.argv)>1 else '1234567'):
    s=np.load(D+f'q179c50V_i{k}.jsonl.sx.npz')
    for l in open(D+f'q179c50V_i{k}.jsonl'):
        x=json.loads(l);q,a=x['rid'].split('_234');a=a[0];X[q,a]=s[x['rid']];G[q]=x['gen'];assert len(X[q,a])==len(x['gen'])-1
        if a=='A': cut[q]=x['meta']['tab'][0][0]-len(x['prompt_ids'])
        if a=='R': assert abs(X[q,a][:,[0,1,2,5,8,14]]).max()==0
Q=sorted(G)
if x['meta']['task']!='math':
    for q in Q:
        g=G[q];c=g.index(TE);s=T.decode(g[c+1:],skip_special_tokens=False);j=s.find('"solution"')
        if j<0: continue
        i=s.rfind('"',0,j);lo=c+1
        while len(T.decode(g[c+1:lo+1],skip_special_tokens=False))<=i: lo+=1
        hin[q]=lo-1
rg=np.random.default_rng(234);ix=rg.integers(0,len(Q),(4000,len(Q)));N=list(cand(np.ones((1,16))));M={}
print(len(Q),'texts, tokens after the cut a text',int(np.mean([len(G[q])-cut[q] for q in Q])),'| hinge found in',len(hin))
for nm in N:
    print('##',nm)
    for a in A:
        v=np.array([cand(X[q,a][cut[q]:])[nm].sum() for q in Q]);b=v[ix].mean(1);M[nm,a]=(v.mean(),v.std()/len(Q)**.5,v);h=np.mean([cand(X[q,a][hin[q]:])[nm].sum() for q in hin]) if hin else 0
        t=np.mean([cand(X[q,a][cut[q]:G[q].index(TE)])[nm].sum() for q in Q]);M[nm,a,'h']=h;print(f'{a} {v.mean():9.4f} [{np.percentile(b,2.5):.4f}, {np.percentile(b,97.5):.4f}] thinking {t:.4f}, from the hinge on {h:.4f}')
    m={a:M[nm,a][0] for a in A};lo,hi=max(m['A'],m['G']),min(m[a] for a in 'QPVDFC');print(f"-> gap {hi/max(lo,1e-9):.2f} (needs 2) | W between: {lo<m['W']<hi} | hinge W/G {M[nm,'W','h']/max(M[nm,'G','h'],1e-9):.2f} (needs 2) | order",' '.join(sorted(A,key=lambda a:m[a])),'| PASS' if hi>=2*lo and lo<m['W']<hi and M[nm,'W','h']>=2*M[nm,'G','h'] else '| fails')
