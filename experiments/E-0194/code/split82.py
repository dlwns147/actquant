"""split82.py: user 12-25 'split into what fits in 16K and what fits in 32K': 160 development maths prompts by where the WHOLLY UNCOMPRESSED model (vLLM, no penalty, one run each) closes its thinking: by 16,384 | by 32,768 | not by 32,768. Closed / right by 16,384 of every 4-bit-weight arm in each class, first seed set. Records only. Container"""
import os,sys,numpy as np
s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/pen17.py').read();sys.argv=['x','0'];X='/SSD/actquant_rloop/work/rloop/experiments';exec(s[s.index("q=open(X"):s.index('D={a:load')].replace("A=sys.argv[1:]","A=[]"))
R='/SSD/actquant_rloop/';J=lambda f:map(json.loads,open(f));TE=248069
def rd(fs,cap=16384):
    o={}
    for f in fs:
        for r in J(R+f):
            if r['meta']['item'] not in G: continue
            g=r['gen'][:cap];r=dict(r,gen=g,stopped=r['stopped'] and len(r['gen'])<=cap);u=one(r);o[r['group']]=(100-u[0],u[1],g.index(TE) if TE in g else 10**6)
    return o
ref=rd(['E-0191/out/f/ref_w16_0.jsonl'],32768);w4=rd(['E-0191/out/f/ref_w4_0.jsonl'],32768);cl={k:0 if v[2]<16384 else 1 if v[2]<32768 else 2 for k,v in ref.items()}
F=lambda n:[f'E-0191/out/f/f{n}_0{h}.jsonl' for h in 'ab'];Z=lambda n:[f'E-0190/out/d/{n}_0.jsonl']
P={'original':['E-0191/out/f/ref_w16_0.jsonl'],'W4, state FP16':Z('EE'),'HX1017':Z('RSR'),'DB7':Z('DBR'),'C9u':F('C9u'),'D9u':F('D9u'),'F1':F('F1'),'HPT (HC+slowest)':F('HPT'),'HET (HC+ours)':F('HET')}
nm=('original closes by 16K','only by 32K','not by 32K');n=[sum(c==i for c in cl.values()) for i in range(3)];print('maths',len(cl),dict(zip(nm,n)));rg=np.random.default_rng(0)
print('W4 weights alone (vLLM): closes by 16K / 32K per class',[(round(np.mean([w4[k][2]<16384 for k in cl if cl[k]==i])*100,1),round(np.mean([w4[k][2]<32768 for k in cl if cl[k]==i])*100,1)) for i in range(3)])
for a,f in P.items():
    if not all(os.path.exists(R+x) for x in f): print(a,'no file');continue
    d=rd(f);m=[]
    for i in range(3):
        K=[k for k in cl if cl[k]==i and k in d];z=np.array([d[k][:2] for k in K]);b=np.array([[d[k][2]<8192,0] for k in K],float);j=rg.integers(0,len(K),(4000,len(K)));m.append('%d: closed %.1f [%.0f, %.0f] right %.1f (closed by 8K %.1f)'%(len(K),z[:,0].mean(),*np.percentile(z[j,0].mean(1),(2.5,97.5)),z[:,1].mean(),100*b[:,0].mean()))
    print('%-18s'%a,' | '.join(m))
