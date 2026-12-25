"""mk87.py: step 87 specs = mk85.py for plans on file: HX (HX1017 deployed: RSR, RSR2), DB7 (deployed: DBR, one seed), DB7v (DB7 + compensation, one seed), REF (wholly uncompressed, two seeds; vLLM). Final texts from the graded row files (end rule included), prompts from bHC specs. Still thinking at 7,392 -> </think> + opened answer -> specs/d87_{X,D,V}_{i}.json, d87_REF.json. Container"""
import json,os
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');R=B+'E-0191/specs/';E=B+'E-0194/b/results/';TE=248069;T0=7392;X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
def tail(m): return [TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
SP={x['group']:x for k in range(8) for x in json.load(open(R+f'bHC_{k:02d}.json'))['rows']};assert len(SP)==634
def rows(n,d):
    o={}
    for s in('','_e35'):
        for t in('math','zebra'):
            f=(E if s else d)+f'rows_{n}_{t}{s}.jsonl'
            if os.path.exists(f): o.update({r['id']:r for r in map(json.loads,open(f))})
    assert set(o)==set(SP),(n,len(o),len(set(o)&set(SP)));return o
A=dict(X=[('RSR',B+'E-0190/results/s2/'),('RSR2',E)],D=[('DBR',B+'E-0190/results/s3/')],V=[('DB7v',E)],REF=[('REF',E),('REF2',E)])
for p,src in A.items():
    o=[]
    for n,d in src:
        c=0
        for k,r in sorted(rows(n,d).items()):
            g=r['gen_ids']
            if len(g)<=T0 or TE in g[:T0]: continue
            x=json.loads(json.dumps(SP[k]));z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=k+'@'+n,seed=r['seed'],hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free',actions=[],sched=[[1,['rsr']]]);x['meta'].update(t0=T0,arm85=n);o.append(x);c+=1
        print(n,'forced',c)
    if p=='REF': json.dump(dict(rows=o),open(R+'d87_REF.json','w'));continue
    N=-(-len(o)//100)
    for i in range(N): json.dump(dict(plan='HX1017' if p=='X' else 'DB7',rows=o[i::N]),open(R+f'd87_{p}_{i}.json','w'))
    print(p,N,'specs')
