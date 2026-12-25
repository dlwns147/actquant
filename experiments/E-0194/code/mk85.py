"""mk85.py: step 85 specs. Every text of HC, HCF, A2F, A2u, A2P (both seeds, 634 items) still thinking at T0 = 7,392 generated tokens: same prefix through its own codec, then </think> and the opened answer (maths: box of step 64m, 64 tokens; puzzles: table of step 64y, 800 tokens) so that all ends by 8,192 -> specs/d85_{H,A}_{i}.json (H: widths HX1017, A: widths A2; rows of all arms and both tasks dealt evenly), RES85.npz (ZERO, HCF, A2F, A2P). Container"""
import json,numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');R=B+'E-0191/specs/';C=B+'E-0191/out/coef/';TE=248069;X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90];T0=7392
z=np.load(C+'RES78.npz');np.savez(C+'RES85.npz',ZERO=np.zeros((24,32)),**{k:z[k] for k in('HCF','A2F','A2P')})
def tail(m): return [TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
def slim(f):
    for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
for pl,arms in(('H',('HC','HCF')),('A',('A2F','A2u','A2P'))):
    o=[]
    for a in arms:
        for s in('','2'):
            n=0;c=0
            for k in range(8):
                S={x['group']:x for x in json.load(open(R+f'b{a}{s}_{k:02d}.json'))['rows']}
                for r in slim(B+f'E-0194/b/{a}{s}_{k:02d}.jsonl'):
                    c+=1;x=S[r['group']];g=r['gen']
                    if len(g)<=T0 or TE in g[:T0]: continue
                    z_=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z_ else X);x.update(rid=x['group']+'@'+a+s,hist=h,t_b=len(h),n_end=T0+800 if z_ else len(h)+64,after='free',actions=[],sched=[[1,['rsr']]]);x['meta'].update(t0=T0,arm85=a+s,res=a if a in('HCF','A2F','A2P') else 'ZERO',gate=1);o.append(x);n+=1
            assert c==634,(a,s,c);print(a+s,'forced',n,'of',c)
    N=-(-len(o)//96)
    for i in range(N): json.dump(dict(plan='HX1017' if pl=='H' else 'A2',rows=o[i::N]),open(R+f'd85_{pl}_{i}.json','w'))
    print(pl,len(o),'rows in',N,'specs')
json.dump(dict(plan='A2',rows=json.load(open(R+'d85_A_0.json'))['rows'][:4]),open(R+'d85_smoke.json','w'))
