"""score193d.py: step 5, natural and forced-close accuracy of the static cells, 88 MATH items x 3 seeds"""
import json, subprocess, sys, numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';E=f'{B}/E-0193';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');A=['RSR','RH2','F3'];SRC=dict(RSR='s2/RSR_%02d',RH2='j/RH2_%02d',F3='j/F3_%02d');P=[];J=lambda f:[json.loads(l) for l in open(f)]
def put(n,R):
    fn=f'{E}/res/rows_{n}_math.jsonl';h=open(fn,'w')
    for r in R: h.write(json.dumps(dict(model='hybrid',bench='math',task='math',arm=n,seed=r['seed'],id=r['rid'],idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=PL[r['rid']],n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)))+'\n')
    h.close();P.append(subprocess.Popen([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','math','--out',f'{E}/res/pu_{n}_math.jsonl'],stdout=subprocess.DEVNULL))
key={};FO={};PL={}
for a in A:
    N=[(k,r) for f,k in [(SRC[a]%c,0) for c in range(8)]+[(f'm/{a}_{k}',k) for k in(1,2)] for r in J(f'{B}/E-0190/out/{f}.jsonl') if r['meta']['task']=='math'];assert len(N)==264
    for q in [f's2RSR_{c:02d}' if a=='RSR' else f'j{a}_{c:02d}' for c in range(8)]+[f'm{a}_1',f'm{a}_2']: PL.update({x['rid']:len(x['prompt_ids']) for x in json.load(open(f'{B}/E-0190/specs/{q}.json'))['rows']})
    key[a]={r['rid']:(r['meta']['idx'],k) for k,r in N};put(f'dn{a}',[r for _,r in N]);X=J(f'{E}/out/d_{a}.jsonl');S={x['rid']:x for x in json.load(open(f'{E}/specs/d_{a}.json'))['rows']};assert len(X)==len(S) and all(x['gen'][:S[x['rid']]['t_b']]==S[x['rid']]['hist'] for x in X);FO[a]={x['rid']:x for x in X};put(f'dc{a}',X)
assert all(p.wait()==0 for p in P);rd=lambda n:{u['id']:100.*(float(u['value'])>0) for u in J(f'{E}/res/pu_{n}_math.jsonl')};V={}
for a in A:
    n,c=rd(f'dn{a}'),rd(f'dc{a}');V[a,'natural']={key[a][i]:v for i,v in n.items()};V[a,'forced']={key[a][i]:c.get(i,v) for i,v in n.items()}
    print(a,'forced texts',len(c),'right',int(sum(c.values())/100),'not finished',sum(not x['stopped'] for x in FO[a].values()),'| same texts naturally right',int(sum(n[i] for i in c)/100))
K=sorted(V['RSR','natural']);items=sorted({i for i,_ in K});rng=np.random.default_rng(0);j=rng.integers(0,len(items),(10000,len(items)));m=lambda k:np.array([[V[k][i,s] for s in range(3)] for i in items]).mean(1);ci=lambda d:[round(float(x),1) for x in (d.mean(),*np.percentile(d[j].mean(1),[2.5,97.5]))]
for w in('natural','forced'): print(w,{a:round(m((a,w)).mean(),1) for a in A},'KV3 - KV2',ci(m(('RSR',w))-m(('RH2',w))),'| FP16 - 7 MB state',ci(m(('F3',w))-m(('RSR',w))))
