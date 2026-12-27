"""read179c.py (container aqrl_e187, CPU): the KVSIGN check of step 179, q179cN0-3 (signs off) against q179cG0-3 (on): 200 N8 items, seed 1. Refuses until all 8 parts are whole. Same scorer as every arm (score169.py; cut at the limit = wrong). NO end rule: a text that stops without </think> stays wrong, counted beside, the same in both arms
frozen: signs IN for all arms if right on - off > 0 and not ended does not rise; else OUT"""
import os,sys,json,subprocess,collections,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk140 as M
E=M.E;A=E[:-len('E-0194/b/')];TE=M.K.K7.TE;R=A+'E-0191/specs/'
from transformers import AutoTokenizer
P=[f'q179c{a}{k}' for a in 'NG' for k in range(4)];miss=[n for n in P if not(os.path.exists(E+n+'.jsonl.info.json') and os.path.exists(E+n+'.jsonl.j107.npz'))]
if miss: sys.exit(f'NOT COMPLETE: {miss}')
T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');V={}
for a in 'NG':
    W=collections.defaultdict(list);no=0
    for k in range(4):
        n=f'q179c{a}{k}';X={x['rid']:x for x in json.load(open(R+n+'.json'))['rows']};r={q['rid']:q for q in M.K.K7.slim(E+n+'.jsonl')};assert set(r)==set(X)
        for g,q in r.items():
            x=X[g];m=x['meta'];assert q['seed']==x['seed'] and q['prompt_ids']==x['prompt_ids'] and (q['stopped'] or len(q['gen'])==x['n_end']),g;no+=q['stopped'] and TE not in q['gen']
            W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm='q179c'+a,seed=q['seed'],id=q['group'],idx=m['idx'],gold=m['gold'],gen_ids=q['gen'],hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(q['gen']),n_gen=len(q['gen']),text=T.decode(q['gen'],skip_special_tokens=False)))
    for t,x in W.items():
        p=E+f'results/rows_q179c{a}_{t}.jsonl';o=p.replace('rows_','pu_');open(p,'w').writelines(json.dumps(y)+'\n' for y in x);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',p,'--task',t,'--out',o],check=True,stdout=subprocess.DEVNULL)
        for l in open(o): q=json.loads(l);V[a,q['task'],q['id']]=(100*q['value'],100*q['hit_cap'],q['n_gen'])
    print({'N':'signs off','G':'signs on'}[a],'stopped without </think>:',no)
I=sorted({k[1:] for k in V});assert len(I)==200 and len(V)==400;rng=np.random.default_rng(0)
for t in('all','math','zebra'):
    J=[i for i in I if t in('all',i[0])];n,g=(np.array([V[(a,)+i] for i in J],float) for a in 'NG');d=g-n;b=d[rng.integers(0,len(J),(10000,len(J)))].mean(1);lo,hi=np.percentile(b,[2.5,97.5],0)
    print(f'{t} {len(J)}: '+'; '.join(f'{w} off {n[:,j].mean():.1f} on {g[:,j].mean():.1f} diff {d[:,j].mean():+.1f} [{lo[j]:.1f}, {hi[j]:.1f}]' for j,w in enumerate(('right','not ended','tokens'))))
    if t=='all': v=d.mean(0)
print('FROZEN RULE:','signs IN for all arms' if v[0]>0 and v[1]<=0 else 'signs OUT for all arms')
