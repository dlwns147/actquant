"""grade139u.py FA|FC|FH (container, CPU): step 139 (c). As grade139.py grade: refuses until all parts + end rule are on file, ledger check (mk139u.checkq), results/pu_d39ARM_{math,zebra}.jsonl by score169.py. Prints no score"""
import os,sys,json,glob,subprocess,collections
import numpy as np,mk139u as M
R,E=M.R,M.E;A=E[:-len('E-0194/b/')];a=sys.argv[1];TE=M.K7.TE;N='d39'+a;n0=410 if a=='FH' else 634;np_=7 if a=='FH' else 8;G={}
P=[f'{N}_{k:02d}' for k in range(np_)];miss=[n for n in P if not(os.path.exists(E+n+'.jsonl.info.json') and os.path.exists(E+n+'.jsonl.j107.npz'))]
if miss: sys.exit(f'NOT COMPLETE, nothing is graded: {miss}')
for n in P:
    d=M.rd('b'+n);X={x['group']:x for x in d['rows']};r={q['group']:q for q in M.K7.slim(E+n+'.jsonl')};assert set(r)==set(X) and not set(r)&set(G);M.checkq(M.npz('b'+n),d)
    for g in X: assert r[g]['seed']==X[g]['seed'] and r[g]['prompt_ids']==X[g]['prompt_ids'] and (r[g]['stopped'] or len(r[g]['gen'])==M.CAP),g
    G|=r
assert len(G)==n0;print(N,n0,'texts, ledger equals the formula at every token PASS');I={g for g,r in G.items() if r['stopped'] and TE not in r['gen']};Z={}
if I:
    f=E+f'e35_{N}.jsonl'
    if not os.path.exists(f+'.info.json'): sys.exit(f'end rule not run: {len(I)}')
    Z={q['group']:q for q in M.K7.slim(f)};assert set(Z)==I
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');W=collections.defaultdict(list)
for g0,r in sorted(G.items()):
    q=Z.get(g0,r);t=len(r['gen']);assert g0 not in Z or (q['gen'][:t-1]==r['gen'][:t-1] and q['gen'][t-1]==TE);g,m=q['gen'],r['meta'];W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=N,seed=r['seed'],id=g0,idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(g),n_gen=len(g),text=T.decode(g,skip_special_tokens=False)))
for t,x in W.items():
    p=E+f'results/rows_{N}_{t}.jsonl';open(p,'w').writelines(json.dumps(y)+'\n' for y in x);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',p,'--task',t,'--out',E+f'results/pu_{N}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
print('graded',a,len(G),'with end rule',len(Z))
