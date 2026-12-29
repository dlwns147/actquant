"""read253.py (host): step 253 by the frozen rule in mk253.py. kl_pq (R || row) a token, row i of .sx.npz belongs to text token i+1; after the stretch's end: next H tokens, H = min(512, tokens left after B1's stretch) of the TEXT, the same in every row (review 1229-0945 B1: 459 to 681 tokens are left in a few texts, so B0, B1 would have been cut short and q biased down; frozen numbers unchanged); the comma after the reasoning string: log p lost there"""
import json,sys,numpy as np
from tokenizers import Tokenizer
s=open('read245.py').read();i=s.index('K={};G={}');exec(s[:i])
KL,LP,LQ=2,12,13;H0=512;V={};C={};HH={};RG=np.random.default_rng(253);PL={}
for b in range(1,9):
    d=json.load(open(SP+f'q179c50V_w{b}.json'));z=np.load(B+f'q179c50V_w{b}.jsonl.sx.npz')
    for r in d['rows']:
        m=r['meta'];a=m['arm'][4:];q=r['group'];x=z[r['rid']];p=len(r['prompt_ids']);h=r['hist'];k=h.index(TE)+1
        if q not in C:
            t=[T.decode([y]) for y in h[k:]];s='';cm=None
            for j,y in enumerate(t):
                s+=y;w=s.find('"solution"')
                if w>=0: break
            w=s.rfind(',',0,w);c=0
            for j,y in enumerate(t):
                c+=len(y)
                if c>w: cm=k+j;break
            C[q]=cm
        e=m['st'][1]-p if a not in 'RN' else m['n1']-p;e=m['n1']+128-p if a[0]=='L' or a in('RN') else e;H=min(H0,len(x)-(m['n1']+256-p-1));assert H>=128;HH[q]=H;v=x[max(0,e-1):e-1+H,KL].sum();cm=C[q];V.setdefault(a,{})[q]=(v,x[cm-1,LP]-x[cm-1,LQ] if cm-1<len(x) and cm>=e else np.nan,x[max(0,m['st'][0]-p-1):max(0,e-1),KL].sum())
Q=sorted(V['R']);G=RG.integers(0,len(Q),(10000,len(Q)));A={a:np.array([v[q] for q in Q]) for a,v in V.items()};H='H';print(len(Q),'texts; H',min(HH.values()),'to',max(HH.values()),', shorter than 512 in',sum(h<512 for h in HH.values()))
for a in A: x=A[a];bt=x[G,0].mean(1);print(f'{a:4} KL in the next {H} tokens {x[:,0].mean():8.2f} [{np.percentile(bt,2.5):.2f}, {np.percentile(bt,97.5):.2f}] median {np.median(x[:,0]):7.2f} | inside the stretch {x[:,2].mean():8.2f} | log p lost at the comma mean {np.nanmean(x[:,1]):7.3f}, over 1 nat in {int((x[:,1]>1).sum())}')
f=lambda n:sum(A[a][:,0] for a in n)/len(n);u,v=f(('B0','B1')),f(('A20','A40','A60','A80'));r=u[G].mean(1)/v[G].mean(1);print('q = %.2f [%.2f, %.2f] (3 = supported, 1.5 = refuted)'%(u.mean()/v.mean(),*np.percentile(r,[2.5,97.5])))

# after p123 (seen on 5 texts by the partner before this line): the SAME tokens for both rows, from n1 + 128 on: L2 (2 bit to n1 + 128) against L1 (to n1); AE and B0 on that window too
W={}
for b in range(1,9):
    d=json.load(open(SP+f'q179c50V_w{b}.json'));z=np.load(B+f'q179c50V_w{b}.jsonl.sx.npz')
    for r in d['rows']:
        m=r['meta'];a=m['arm'][4:]
        if a in('L1','L2','AE','B0','S0','F0'): p=len(r['prompt_ids']);e=m['n1']+128-p;x=z[r['rid']];W.setdefault(a,{})[r['group']]=(x[e-1:e-1+HH[r['group']],KL].sum(),x[C[r['group']]-1,LP]-x[C[r['group']]-1,LQ])
for a,b in(('L2','L1'),('B0','AE'),('S0','F0')):
    for j,n in((0,'KL on the same tokens'),(1,'log p lost at the comma')):
        u,v=(np.array([W[k][q][j] for q in Q]) for k in(a,b));t=(u-v)[G].mean(1);print(f'{a} {u.mean():.3f}, {b} {v.mean():.3f}: {n}, difference {(u-v).mean():+.3f} [{np.percentile(t,2.5):.3f}, {np.percentile(t,97.5):.3f}], larger in {(u>v).sum()} of {len(Q)}')
