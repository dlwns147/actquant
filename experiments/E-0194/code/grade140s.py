"""grade140s.py = grade140.py for seed 1 only (parts 00 to 03), out d40ARM1. ARM (aS aO aP aU, bS ..): container, CPU. Step 140: refuses until every part and the end rule are on file; ledger check, then results/pu_d40ARM_{math,zebra}.jsonl by score169.py (a text cut at the limit = wrong). Prints no score. ids = group#seed number
read140.py reads them"""
import os,sys,json,glob,subprocess,collections
import numpy as np, mk140 as M
R,E=M.R,M.E;A=E[:-len('E-0194/b/')];a=sys.argv[1];TE=M.K.K7.TE;N='d40'+a+'1'
S=sorted(glob.glob(R+f'bd40{a}_0[0-3].json'));miss=[f for f in S if not os.path.exists(E+os.path.basename(f)[1:-5]+'.jsonl.info.json') or not os.path.exists(E+os.path.basename(f)[1:-5]+'.jsonl.j107.npz')]
if miss or not S: sys.exit(f'NOT COMPLETE, nothing is graded: {[os.path.basename(f) for f in miss]}')
G={};L=M.CL[{'a':'N4','b':'N8','c':'N16'}[a[0]]][1]
for f in S:
    n=os.path.basename(f)[1:-5];d=json.load(open(f));X={x['rid']:x for x in d['rows']};r={q['rid']:q for q in M.K.K7.slim(E+n+'.jsonl')};assert set(r)==set(X) and not set(r)&set(G);M.check(dict(np.load(E+n+'.jsonl.j107.npz').items()),d)
    for g in X: assert r[g]['seed']==X[g]['seed'] and r[g]['prompt_ids']==X[g]['prompt_ids'] and (r[g]['stopped'] or len(r[g]['gen'])==L),g
    G|=r
print(N,len(G),'texts, ledger equals the formula at every token PASS',flush=True)
I={g for g,r in G.items() if r['stopped'] and TE not in r['gen']};Z={}
if I:
    n=f'e35_{N}'
    if not os.path.exists(E+n+'.jsonl.info.json'): sys.exit(f'end rule not run ({len(I)} texts): end140s.py {a}, then run140s.sh {n}')
    Z={q['rid'][:-1]:q for q in M.K.K7.slim(E+n+'.jsonl')};assert set(Z)==I
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');W=collections.defaultdict(list)
for g0,r in sorted(G.items()):
    q=Z.get(g0,r);t=len(r['gen']);assert g0 not in Z or (q['gen'][:t-1]==r['gen'][:t-1] and q['gen'][t-1]==TE);g,m=q['gen'],r['meta'];W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=N,seed=r['seed'],id=r['group']+'#'+g0[-1],idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(g),n_gen=len(g),text=T.decode(g,skip_special_tokens=False)))
for t,x in W.items():
    p=E+f'results/rows_{N}_{t}.jsonl';open(p,'w').writelines(json.dumps(y)+'\n' for y in x);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',p,'--task',t,'--out',E+f'results/pu_{N}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
print('graded',a,len(G),'with end rule',len(Z))
