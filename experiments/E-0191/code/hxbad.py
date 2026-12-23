"""hxbad.py: why did HX (compensated HX1017) collapse? text at several depths, entropy / log p by time, first loop, residual law of pass 2 by width"""
import json,os,sys,numpy as np,torch
from transformers import AutoTokenizer
X='/SSD/actquant_rloop/work/rloop/experiments/E-0191/'; T=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); sys.argv=['x']; sys.path.insert(0,X+'code'); import mkcmp
def rows(f): return [json.loads(l) for l in open(f)]
H=rows(X+'calls/c_out/HX1017_p2_0.jsonl'); W=rows(X+'calls/c_out/W5S_p2_0.jsonl'); E=rows('out/d/EE_0.jsonl')
bins=[0,256,512,1024,2048,4096,6144,8192,12288,16384]
for n,R in (('HX',H),('WX',W),('exact',E)):
    o=[]
    for l,h in zip(bins,bins[1:]):
        v=[np.array(r['st'])[l:h,[0,3]].mean(0) for r in R if len(r['st'])>=h]; o.append((len(v),*np.round(np.mean(v,0),2).tolist(),round(float(np.mean([len(set(r['gen'][l:h]))/(h-l) for r in R if len(r['gen'])>=h])),3)) if v else None)
    print(n,'by depth',bins,'(rows, log p, entropy, distinct tokens)',o)
for r in H[:60:12]:
    print('#####',r['rid'],len(r['gen']))
    for t in (500,2000,6000,-150):
        if len(r['gen'])>abs(t)+120: print(t,repr(T.decode(r['gen'][t:t+110] if t>0 else r['gen'][t:])))
A='/SSD/actquant_rloop/'
for p,pl in (('HX1017',A+'E-0183/plans/HX1017.pt'),('W5S',A+'E-0190/plans/W5S.pt')):
    PL=torch.load(pl,map_location='cpu',weights_only=False)['plan']; b=np.array([[int(x) for x in PL[k][0]] for k in sorted(PL)]); m,ok=mkcmp.fit(np.load(X+f'calls/law_out/{p}_p2.jsonl.gain.npz')['gram'].astype(float).sum(0)); L=np.load(A+f'E-0191/out/coef/{p}_lin.npz'); w=np.stack([L[x] for x in 'abc'],-1); c=np.load(X+f'calls/coef/{p}_p2_cmp.npz')
    for n in (2,3,4,6,8):
        s=(b==n)&ok
        if s.any(): print(p,n,'bit heads',int(s.sum()),'a b c deployed',w[s].mean(0).round(4),'now',m[s].mean(0).round(4),'a now 5/50/95/max',np.percentile(m[s][:,0],[5,50,95,100]).round(4),'a>.001:',int((m[s][:,0]>.001).sum()),'ah',np.percentile(c['ah'][s],[50,95]).round(3))
    i=np.argsort(-np.where(ok,m[...,0],-9),axis=None)[:12]; print(p,'heads with most growth (layer, head, bits, a, b, c)',[(int(j//32),int(j%32),int(b.flat[j]),*m.reshape(-1,3)[j].round(4).tolist()) for j in i])
